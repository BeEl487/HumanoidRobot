// ODrive CAN console -- type commands over USB serial, Teensy sends them as
// CANSimple frames to MKS ODrive Minis (custom fw fork `dev-get_iq`, ODrive v0.5.1).
//
// Build/flash:   pio run -e console -t upload
// Talk to it:    pio device monitor -e console --echo --eol LF
//
// Command IDs and payloads were checked against the fork's actual
// Firmware/communication/can_simple.cpp (not the upstream ODrive docs). Notable
// differences from current ODrive docs:
//   - 0x0F is Set_Vel_Limit only (no current limit field).
//   - No Set_Linear_Count / Set_Pos_Gain / Set_Vel_Gains on this firmware.
//   - Heartbeat payload = axis_error (u32) + axis_state (u32). No pos estimate.
//   - Get_Encoder_Estimates and Get_Iq reply to ANY frame; the other Get_* need RTR.
//   - Every frame addressed to an axis feeds its watchdog.
//
// Units: position in turns, velocity in turns/s, torque in Nm (motor side).
//
// Quick start (one motor on CAN1, node 0):
//   node 0      -> talk to node 0
//   clear       -> clear errors
//   calib       -> full calibration (motor beeps + spins), wait for state 1 (IDLE)
//   pm          -> position mode, passthrough input
//   cl          -> closed loop
//   p 0.5       -> go to 0.5 turns
//   vm / v 2    -> velocity mode, spin at 2 turns/s
//   idle        -> release motor

#include <FlexCAN_T4.h>
#include <string.h>
#include <stdlib.h>

// ---- CAN buses (Teensy 4.1 pins: CAN1 22/23, CAN2 0/1, CAN3 30/31) ----------
FlexCAN_T4<CAN1, RX_SIZE_256, TX_SIZE_16> can1;
FlexCAN_T4<CAN2, RX_SIZE_256, TX_SIZE_16> can2;
FlexCAN_T4<CAN3, RX_SIZE_256, TX_SIZE_16> can3;
static constexpr uint32_t kBaudRate = 250000;  // ODrive stock default

// ---- CANSimple command IDs (fork's can_simple.hpp enum) --------------------
enum Cmd : uint8_t {
  HEARTBEAT = 0x01,
  ESTOP = 0x02,
  GET_MOTOR_ERROR = 0x03,
  GET_ENCODER_ERROR = 0x04,
  GET_SENSORLESS_ERROR = 0x05,
  SET_AXIS_NODE_ID = 0x06,
  SET_AXIS_REQUESTED_STATE = 0x07,
  GET_ENCODER_ESTIMATES = 0x09,
  GET_ENCODER_COUNT = 0x0A,
  SET_CONTROLLER_MODES = 0x0B,
  SET_INPUT_POS = 0x0C,
  SET_INPUT_VEL = 0x0D,
  SET_INPUT_TORQUE = 0x0E,
  SET_VEL_LIMIT = 0x0F,
  START_ANTICOGGING = 0x10,
  SET_TRAJ_VEL_LIMIT = 0x11,
  SET_TRAJ_ACCEL_LIMITS = 0x12,
  SET_TRAJ_INERTIA = 0x13,
  GET_IQ = 0x14,
  GET_SENSORLESS_ESTIMATES = 0x15,
  REBOOT = 0x16,
  GET_VBUS_VOLTAGE = 0x17,
  CLEAR_ERRORS = 0x18,
};

// ODrive v0.5.1 enums
enum AxisState : int32_t {
  ST_IDLE = 1, ST_STARTUP = 2, ST_FULL_CALIB = 3, ST_MOTOR_CALIB = 4,
  ST_INDEX_SEARCH = 6, ST_ENCODER_OFFSET_CALIB = 7, ST_CLOSED_LOOP = 8,
};
enum ControlMode : int32_t { CM_VOLTAGE = 0, CM_TORQUE = 1, CM_VELOCITY = 2, CM_POSITION = 3 };
enum InputMode : int32_t {
  IM_INACTIVE = 0, IM_PASSTHROUGH = 1, IM_VEL_RAMP = 2, IM_POS_FILTER = 3,
  IM_MIX_CHANNELS = 4, IM_TRAP_TRAJ = 5, IM_TORQUE_RAMP = 6, IM_MIRROR = 7,
};

// ---- State -----------------------------------------------------------------
static uint8_t g_bus = 1;      // active bus for outgoing commands
static uint8_t g_node = 0;     // active node id
static bool g_monitor = false; // print every received frame raw
static uint32_t g_watch_ms = 0;  // >0: poll encoder estimates at this period
static uint32_t g_last_watch = 0;

struct HbState { bool seen; uint32_t err; uint32_t state; uint32_t last_ms; };
static HbState g_hb[4][64];  // [bus][node]

// ---- CAN helpers -----------------------------------------------------------
static int canWrite(uint8_t bus, CAN_message_t &m) {
  switch (bus) {
    case 1: return can1.write(m);
    case 2: return can2.write(m);
    case 3: return can3.write(m);
  }
  return 0;
}

static void send(uint8_t cmd, const uint8_t *data = nullptr, uint8_t len = 0, bool rtr = false) {
  CAN_message_t m;
  m.id = ((uint32_t)g_node << 5) | (cmd & 0x1F);
  m.flags.extended = 0;
  m.flags.remote = rtr;
  m.len = rtr ? 8 : len;
  memset(m.buf, 0, 8);
  if (data && len) memcpy(m.buf, data, len);
  if (canWrite(g_bus, m) <= 0) Serial.println("! TX failed (bus off / no ACK? check wiring + termination)");
}

static void sendF(uint8_t cmd, float a) { send(cmd, (uint8_t *)&a, 4); }
static void sendFF(uint8_t cmd, float a, float b) {
  uint8_t d[8]; memcpy(d, &a, 4); memcpy(d + 4, &b, 4); send(cmd, d, 8);
}
static void sendII(uint8_t cmd, int32_t a, int32_t b) {
  uint8_t d[8]; memcpy(d, &a, 4); memcpy(d + 4, &b, 4); send(cmd, d, 8);
}
static void sendI(uint8_t cmd, int32_t a) { send(cmd, (uint8_t *)&a, 4); }
static void request(uint8_t cmd) { send(cmd, nullptr, 0, true); }

static void setState(int32_t s) { sendI(SET_AXIS_REQUESTED_STATE, s); }
static void setModes(int32_t cm, int32_t im) { sendII(SET_CONTROLLER_MODES, cm, im); }

static float f32(const uint8_t *b) { float f; memcpy(&f, b, 4); return f; }
static uint32_t u32(const uint8_t *b) { uint32_t v; memcpy(&v, b, 4); return v; }
static int32_t i32(const uint8_t *b) { int32_t v; memcpy(&v, b, 4); return v; }

static const char *stateName(uint32_t s) {
  switch (s) {
    case 0: return "UNDEFINED"; case 1: return "IDLE"; case 2: return "STARTUP";
    case 3: return "FULL_CALIB"; case 4: return "MOTOR_CALIB"; case 6: return "INDEX_SEARCH";
    case 7: return "ENC_OFFSET_CALIB"; case 8: return "CLOSED_LOOP"; case 9: return "LOCKIN_SPIN";
    case 10: return "ENC_DIR_FIND"; case 11: return "HOMING";
  }
  return "?";
}

// ---- RX decode -------------------------------------------------------------
static void handleRx(uint8_t bus, const CAN_message_t &m) {
  if (m.flags.extended) return;
  const uint8_t node = (m.id >> 5) & 0x3F;
  const uint8_t cmd = m.id & 0x1F;
  const uint8_t *b = m.buf;

  if (g_monitor) {
    Serial.printf("  [CAN%u] id=0x%03lX node=%u cmd=0x%02X len=%u%s data=", bus, m.id, node, cmd, m.len,
                  m.flags.remote ? " RTR" : "");
    for (uint8_t i = 0; i < m.len; i++) Serial.printf("%02X ", b[i]);
    Serial.println();
  }
  if (m.flags.remote) return;  // our own requests echoed by other nodes? ignore

  switch (cmd) {
    case HEARTBEAT: {
      HbState &h = g_hb[bus][node];
      const uint32_t err = u32(b), st = u32(b + 4);
      if (!h.seen || h.err != err || h.state != st) {
        Serial.printf("<CAN%u n%u> state=%lu %s  axis_err=0x%08lX%s\n", bus, node, st, stateName(st), err,
                      h.seen ? "" : "  (first heartbeat)");
      }
      h.seen = true; h.err = err; h.state = st; h.last_ms = millis();
      break;
    }
    case GET_ENCODER_ESTIMATES:
      Serial.printf("<CAN%u n%u> pos=%.4f turns  vel=%.4f turns/s\n", bus, node, f32(b), f32(b + 4));
      break;
    case GET_IQ:
      Serial.printf("<CAN%u n%u> Iq_setpoint=%.3f A  Iq_measured=%.3f A\n", bus, node, f32(b), f32(b + 4));
      break;
    case GET_VBUS_VOLTAGE:
      Serial.printf("<CAN%u n%u> vbus=%.2f V\n", bus, node, f32(b));
      break;
    case GET_MOTOR_ERROR:
      Serial.printf("<CAN%u n%u> motor_err=0x%08lX\n", bus, node, u32(b));
      break;
    case GET_ENCODER_ERROR:
      Serial.printf("<CAN%u n%u> encoder_err=0x%08lX\n", bus, node, u32(b));
      break;
    case GET_SENSORLESS_ERROR:
      Serial.printf("<CAN%u n%u> sensorless_err=0x%08lX\n", bus, node, u32(b));
      break;
    case GET_ENCODER_COUNT:
      Serial.printf("<CAN%u n%u> shadow_count=%ld  count_in_cpr=%ld\n", bus, node, i32(b), i32(b + 4));
      break;
    case GET_SENSORLESS_ESTIMATES:
      Serial.printf("<CAN%u n%u> sensorless pos=%.4f vel=%.4f\n", bus, node, f32(b), f32(b + 4));
      break;
  }
}

static void pollRx() {
  CAN_message_t m;
  while (can1.read(m)) handleRx(1, m);
  while (can2.read(m)) handleRx(2, m);
  while (can3.read(m)) handleRx(3, m);
}

// ---- Command parsing -------------------------------------------------------
static void help() {
  Serial.println(F(
    "\n=== ODrive CAN console (CANSimple, fw v0.5.1 fork) ===  units: turns, turns/s, Nm\n"
    "TARGET      bus <1-3> | node <id> | status | scan\n"
    "MOTION      p <pos> [vel_ff] [torque_ff]   set position\n"
    "            v <vel> [torque_ff]            set velocity\n"
    "            t <torque>                     set torque\n"
    "MODES       pm  = position + passthrough   tp = position + trap trajectory\n"
    "            pf  = position + pos filter    vm = velocity + passthrough\n"
    "            vr  = velocity + vel ramp      tm = torque + passthrough\n"
    "            mode <control> <input>         (control: 0 volt 1 torque 2 vel 3 pos)\n"
    "STATE       idle | cl (closed loop) | calib (full) | mcalib | ocalib | index | state <n>\n"
    "LIMITS      vlim <turns/s> | tvlim <turns/s> | taccel <accel> <decel> | inertia <x>\n"
    "READ        enc | iq | vbus | merr | eerr | serr | count | sless | errs (all errors)\n"
    "            watch <ms> (poll enc every ms, 0=off) | mon on|off (raw frames)\n"
    "MISC        clear | estop | reboot | anticog | setid <new_id> | raw <cmd_hex> [bytes_hex..]\n"
    "            rtr <cmd_hex>   send a remote request\n"
    "Type a bare number to set position, e.g. '0.25'.  Prefix '<node>:' to target once, e.g. '2:p 1'.\n"));
}

static void status() {
  Serial.printf("active: CAN%u node %u | monitor=%s watch=%lums\n", g_bus, g_node, g_monitor ? "on" : "off",
                g_watch_ms);
  for (uint8_t bus = 1; bus <= 3; bus++)
    for (uint8_t n = 0; n < 64; n++) {
      const HbState &h = g_hb[bus][n];
      if (!h.seen) continue;
      const uint32_t age = millis() - h.last_ms;
      Serial.printf("  CAN%u n%-2u state=%lu %-16s axis_err=0x%08lX  last hb %lums ago%s\n", bus, n, h.state,
                    stateName(h.state), h.err, age, age > 1000 ? "  (STALE)" : "");
    }
}

static bool argF(char *tok, float &out) {
  if (!tok) return false;
  char *end; out = strtof(tok, &end); return end != tok;
}
static bool argI(char *tok, long &out, int base = 10) {
  if (!tok) return false;
  char *end; out = strtol(tok, &end, base); return end != tok;
}

static void execute(char *line) {
  // optional one-shot "<node>:" prefix
  uint8_t saved_node = g_node;
  bool one_shot = false;
  char *colon = strchr(line, ':');
  if (colon) {
    *colon = 0; long n;
    if (argI(line, n) && n >= 0 && n < 64) { g_node = n; one_shot = true; line = colon + 1; }
    else { *colon = ':'; }
  }

  char *c = strtok(line, " \t");
  if (!c) { if (one_shot) g_node = saved_node; return; }
  char *a1 = strtok(nullptr, " \t");
  char *a2 = strtok(nullptr, " \t");
  char *a3 = strtok(nullptr, " \t");
  float f1, f2, f3; long l1, l2;

  // bare number -> position
  if (argF(c, f1) && (isdigit(c[0]) || c[0] == '-' || c[0] == '.' || c[0] == '+')) {
    sendFF(SET_INPUT_POS, f1, 0);  // bytes 4-7 = 0 -> vel_ff=0, torque_ff=0
    Serial.printf("-> n%u pos %.4f\n", g_node, f1);
  }
  else if (!strcmp(c, "help") || !strcmp(c, "?")) help();
  else if (!strcmp(c, "status") || !strcmp(c, "s")) status();
  else if (!strcmp(c, "bus")) {
    if (argI(a1, l1) && l1 >= 1 && l1 <= 3) { g_bus = l1; Serial.printf("bus = CAN%u\n", g_bus); }
    else Serial.println("usage: bus <1-3>");
  }
  else if (!strcmp(c, "node") || !strcmp(c, "n")) {
    if (argI(a1, l1) && l1 >= 0 && l1 < 64) { g_node = saved_node = l1; Serial.printf("node = %u\n", g_node); }
    else Serial.println("usage: node <0-63>");
  }
  else if (!strcmp(c, "scan")) {
    Serial.println("nodes seen via heartbeat:"); status();
  }
  // --- motion ---
  else if (!strcmp(c, "p")) {
    if (!argF(a1, f1)) { Serial.println("usage: p <pos> [vel_ff] [torque_ff]"); }
    else {
      argF(a2, f2) || (f2 = 0); argF(a3, f3) || (f3 = 0);
      uint8_t d[8];
      int16_t vff = (int16_t)constrain(lroundf(f2 * 1000.0f), -32768, 32767);
      int16_t tff = (int16_t)constrain(lroundf(f3 * 1000.0f), -32768, 32767);
      memcpy(d, &f1, 4); memcpy(d + 4, &vff, 2); memcpy(d + 6, &tff, 2);
      send(SET_INPUT_POS, d, 8);
      Serial.printf("-> n%u pos %.4f (vel_ff %.3f, torque_ff %.3f)\n", g_node, f1, f2, f3);
    }
  }
  else if (!strcmp(c, "v")) {
    if (!argF(a1, f1)) Serial.println("usage: v <vel> [torque_ff]");
    else { argF(a2, f2) || (f2 = 0); sendFF(SET_INPUT_VEL, f1, f2); Serial.printf("-> n%u vel %.4f\n", g_node, f1); }
  }
  else if (!strcmp(c, "t")) {
    if (!argF(a1, f1)) Serial.println("usage: t <torque_Nm>");
    else { sendF(SET_INPUT_TORQUE, f1); Serial.printf("-> n%u torque %.4f\n", g_node, f1); }
  }
  // --- modes ---
  else if (!strcmp(c, "pm")) { setModes(CM_POSITION, IM_PASSTHROUGH); Serial.println("-> position / passthrough"); }
  else if (!strcmp(c, "tp")) { setModes(CM_POSITION, IM_TRAP_TRAJ); Serial.println("-> position / trap traj"); }
  else if (!strcmp(c, "pf")) { setModes(CM_POSITION, IM_POS_FILTER); Serial.println("-> position / pos filter"); }
  else if (!strcmp(c, "vm")) { setModes(CM_VELOCITY, IM_PASSTHROUGH); Serial.println("-> velocity / passthrough"); }
  else if (!strcmp(c, "vr")) { setModes(CM_VELOCITY, IM_VEL_RAMP); Serial.println("-> velocity / vel ramp"); }
  else if (!strcmp(c, "tm")) { setModes(CM_TORQUE, IM_PASSTHROUGH); Serial.println("-> torque / passthrough"); }
  else if (!strcmp(c, "mode")) {
    if (argI(a1, l1) && argI(a2, l2)) { setModes(l1, l2); Serial.printf("-> control_mode %ld input_mode %ld\n", l1, l2); }
    else Serial.println("usage: mode <control 0-3> <input 0-7>");
  }
  // --- state ---
  else if (!strcmp(c, "idle")) { setState(ST_IDLE); Serial.println("-> IDLE"); }
  else if (!strcmp(c, "cl")) { setState(ST_CLOSED_LOOP); Serial.println("-> CLOSED_LOOP"); }
  else if (!strcmp(c, "calib")) { setState(ST_FULL_CALIB); Serial.println("-> FULL_CALIBRATION (motor will move)"); }
  else if (!strcmp(c, "mcalib")) { setState(ST_MOTOR_CALIB); Serial.println("-> MOTOR_CALIBRATION"); }
  else if (!strcmp(c, "ocalib")) { setState(ST_ENCODER_OFFSET_CALIB); Serial.println("-> ENCODER_OFFSET_CALIBRATION"); }
  else if (!strcmp(c, "index")) { setState(ST_INDEX_SEARCH); Serial.println("-> ENCODER_INDEX_SEARCH"); }
  else if (!strcmp(c, "state")) {
    if (argI(a1, l1)) { setState(l1); Serial.printf("-> state %ld %s\n", l1, stateName(l1)); }
    else Serial.println("usage: state <n>  (1 idle, 3 full calib, 4 motor calib, 6 index, 7 offset calib, 8 closed loop)");
  }
  // --- limits ---
  else if (!strcmp(c, "vlim")) { if (argF(a1, f1)) { sendF(SET_VEL_LIMIT, f1); Serial.printf("-> vel_limit %.3f\n", f1); } else Serial.println("usage: vlim <turns/s>"); }
  else if (!strcmp(c, "tvlim")) { if (argF(a1, f1)) { sendF(SET_TRAJ_VEL_LIMIT, f1); Serial.printf("-> traj vel_limit %.3f\n", f1); } else Serial.println("usage: tvlim <turns/s>"); }
  else if (!strcmp(c, "taccel")) {
    if (argF(a1, f1)) { if (!argF(a2, f2)) f2 = f1; sendFF(SET_TRAJ_ACCEL_LIMITS, f1, f2); Serial.printf("-> traj accel %.3f decel %.3f\n", f1, f2); }
    else Serial.println("usage: taccel <accel> [decel]");
  }
  else if (!strcmp(c, "inertia")) { if (argF(a1, f1)) { sendF(SET_TRAJ_INERTIA, f1); Serial.printf("-> inertia %.4f\n", f1); } else Serial.println("usage: inertia <x>"); }
  // --- reads ---
  else if (!strcmp(c, "enc") || !strcmp(c, "e")) request(GET_ENCODER_ESTIMATES);
  else if (!strcmp(c, "iq")) request(GET_IQ);
  else if (!strcmp(c, "vbus")) request(GET_VBUS_VOLTAGE);
  else if (!strcmp(c, "merr")) request(GET_MOTOR_ERROR);
  else if (!strcmp(c, "eerr")) request(GET_ENCODER_ERROR);
  else if (!strcmp(c, "serr")) request(GET_SENSORLESS_ERROR);
  else if (!strcmp(c, "count")) request(GET_ENCODER_COUNT);
  else if (!strcmp(c, "sless")) request(GET_SENSORLESS_ESTIMATES);
  else if (!strcmp(c, "errs")) {
    const HbState &h = g_hb[g_bus][g_node];
    if (h.seen) Serial.printf("<CAN%u n%u> axis_err=0x%08lX (from heartbeat)\n", g_bus, g_node, h.err);
    request(GET_MOTOR_ERROR); request(GET_ENCODER_ERROR);
  }
  else if (!strcmp(c, "watch")) {
    if (argI(a1, l1) && l1 >= 0) { g_watch_ms = l1; Serial.printf("watch = %lums\n", g_watch_ms); }
    else Serial.println("usage: watch <ms>  (0 = off)");
  }
  else if (!strcmp(c, "mon")) { g_monitor = a1 && !strcmp(a1, "on"); Serial.printf("monitor %s\n", g_monitor ? "on" : "off"); }
  // --- misc ---
  else if (!strcmp(c, "clear")) { send(CLEAR_ERRORS); Serial.println("-> clear errors"); }
  else if (!strcmp(c, "estop")) { send(ESTOP); Serial.println("-> ESTOP (axis error set; 'clear' to recover)"); }
  else if (!strcmp(c, "reboot")) { send(REBOOT); Serial.println("-> reboot"); }
  else if (!strcmp(c, "anticog")) { send(START_ANTICOGGING); Serial.println("-> start anticogging calibration"); }
  else if (!strcmp(c, "setid")) {
    if (argI(a1, l1) && l1 >= 0 && l1 < 64) {
      sendI(SET_AXIS_NODE_ID, l1);
      Serial.printf("-> node %u now answers as %ld (RAM only -- save config over USB to persist)\n", g_node, l1);
      if (!one_shot) g_node = saved_node = l1;
    } else Serial.println("usage: setid <0-63>");
  }
  else if (!strcmp(c, "raw") || !strcmp(c, "rtr")) {
    if (!argI(a1, l1, 16)) { Serial.println("usage: raw <cmd_hex> [byte_hex ...] | rtr <cmd_hex>"); }
    else if (c[1] == 't') { request(l1); }
    else {
      uint8_t d[8]; uint8_t n = 0; long v;
      char *tok = a2;
      while (tok && n < 8) { if (argI(tok, v, 16)) d[n++] = v; tok = (tok == a2) ? a3 : strtok(nullptr, " \t"); }
      send(l1, d, n);
      Serial.printf("-> raw cmd 0x%02lX len %u\n", l1, n);
    }
  }
  else Serial.printf("unknown command '%s' -- type help\n", c);

  if (one_shot) g_node = saved_node;
}

// ---- Arduino ---------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  const uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}

  can1.begin(); can1.setBaudRate(kBaudRate);
  can2.begin(); can2.setBaudRate(kBaudRate);
  can3.begin(); can3.setBaudRate(kBaudRate);

  help();
  Serial.printf("CAN1/2/3 @ %lu bps. Active: CAN%u node %u. Heartbeats print on change.\n> ", kBaudRate, g_bus, g_node);
}

void loop() {
  pollRx();

  static char buf[128];
  static uint8_t len = 0;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\r' || ch == '\n') {
      if (len) { buf[len] = 0; execute(buf); len = 0; Serial.print("> "); }
    } else if (ch == 8 || ch == 127) {
      if (len) len--;
    } else if (len < sizeof(buf) - 1) {
      buf[len++] = ch;
    }
  }

  if (g_watch_ms && millis() - g_last_watch >= g_watch_ms) {
    g_last_watch = millis();
    request(GET_ENCODER_ESTIMATES);
  }
}
