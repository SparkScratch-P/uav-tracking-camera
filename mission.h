#ifndef MISSION_H
#define MISSION_H

// ============================================================
// mission.h
// YOLO Shared Memory Reader + MAVLink Pitch Gimbal Compensation
// ============================================================
// All logic lives here. main.c only calls:
//   mission_init()
//   mission_wait_frame()
//   target_visible()
//   servo_lock()
//   servo_idle()
//   mission_shutdown()
//
// Struct layout MUST exactly match Python struct.pack format:
//   "Iiiii20s"
//   uint32_t frame_id  (4 bytes)
//   int32_t  x         (4 bytes)
//   int32_t  y         (4 bytes)
//   int32_t  width     (4 bytes)
//   int32_t  height    (4 bytes)
//   char     label[20] (20 bytes)
//   Total = 40 bytes
// ============================================================

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <string.h>
#include <signal.h>
#include <termios.h>
#include <errno.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

#include "./c_library_v2/common/mavlink.h"

// ============================================================
// Data Structure  (must match Python SHM_FORMAT = "Iiiii20s")
// ============================================================
typedef struct __attribute__((packed))
{
    uint32_t frame_id;
    int32_t  x;
    int32_t  y;
    int32_t  width;
    int32_t  height;
    char     label[20];
} YoloData;

_Static_assert(sizeof(YoloData) == 40,
    "YoloData size mismatch — check struct layout against Python SHM_FORMAT");

// ============================================================
// Servo Config
// ============================================================
#define SERIAL_PORT_SERVO   "/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0"
#define SERIAL_PORT_PX4     "/dev/serial/by-id/usb-3D_Robotics_PX4_FMU_v5.x_0-if00"
#define SERIAL_BAUD_SERVO   B115200
#define SERIAL_BAUD_PX4     B115200
#define SERVO_MIN           0
#define SERVO_MAX           90
#define SERVO_INIT          45      // start centred

// ============================================================
// PID Config  (baseline, at full aggressiveness)
// ============================================================
#define PID_KP              2.5f
#define PID_KI              0.10f
#define PID_KD              0.60f
#define PID_I_CLAMP         3.0f
#define PID_OUT_CLAMP       12.0f
#define FRAME_HALF_H        195.0f

// ============================================================
// Detection filter / deadband  (baseline, far target)
// ============================================================
#define LOW_PASS_ALPHA      0.3f
#define DEADBAND_FAR        0.03f   // normal deadband (normalised)
#define DEADBAND_NEAR       0.12f   // deadband at maximum proximity

// ============================================================
// Adaptive Gain Scheduling
// ============================================================
//
// aggressiveness ∈ [AGGR_MIN, 1.0]
//   1.0  → far target, normal PID gains, small deadband, no step cap
//   0.0  → closest possible target, minimum gains, large deadband, tight step cap
//
// The factor is the product of two sub-factors, each ∈ [0,1]:
//
//   f_size  – based on the detected object's height relative to frame.
//             Large object (close) → low f_size.
//
//   f_angle – based on the current servo angle.
//             Low angle (gimbal pointing down) → low f_angle.
//
// Final aggressiveness = lerp of the two factors, clamped to AGGR_MIN.
//
// ── Size factor thresholds (normalised object height 0..1) ──────────────
// Object height is normalised as: nh = snap.height / (2 * FRAME_HALF_H)
// nh < SIZE_THRESH_FAR  → f_size = 1.0   (definitely distant)
// nh > SIZE_THRESH_NEAR → f_size = 0.0   (definitely close)
// Between the two     → linear ramp
#define SIZE_THRESH_FAR     0.20f   // object occupies <20% of frame height → far
#define SIZE_THRESH_NEAR    0.55f   // object occupies >55% of frame height → close

// ── Angle factor thresholds (degrees) ──────────────────────────────────
// servo_angle > ANGLE_THRESH_HIGH → f_angle = 1.0  (pointing level/up, safe)
// servo_angle < ANGLE_THRESH_LOW  → f_angle = 0.0  (pointing very low, sensitive)
// Between the two                 → linear ramp
#define ANGLE_THRESH_HIGH   40.0f
#define ANGLE_THRESH_LOW    20.0f

// ── Hard angle override ─────────────────────────────────────────────────
// When servo_angle drops below ANGLE_HARD_CEIL, aggressiveness is capped
// to this value regardless of object size.  This prevents f_size=1 (small
// distant object) from restoring full gains while the gimbal is in the
// geometrically sensitive low-angle zone.
// Set ANGLE_HARD_CEIL_DEG to the angle below which you want the cap active.
#define ANGLE_HARD_CEIL_DEG  25.0f   // cap activates below this angle
#define ANGLE_HARD_CEIL_VAL  0.35f   // aggressiveness ceiling when cap is active

// ── Max step override for very low angles ───────────────────────────────
// Below this angle the per-frame step is hard-limited independently of the
// normal aggr-scaled step, because low-angle geometry amplifies each step.
#define ANGLE_STEP_LOCK_DEG  20.0f   // below this angle, enforce tight step cap
#define ANGLE_STEP_LOCK_MAX   1.5f   // max deg/frame when angle < ANGLE_STEP_LOCK_DEG

// ── Blending weights (size is primary, angle secondary) ─────────────────
#define W_SIZE              0.65f   // weight of f_size in aggressiveness
#define W_ANGLE             0.35f   // weight of f_angle in aggressiveness

// ── Floor: never go below this aggressiveness ────────────────────────────
#define AGGR_MIN            0.15f

// ── Gain scaling at minimum aggressiveness ──────────────────────────────
// Applied as: kp_eff = PID_KP * lerp(KP_SCALE_MIN, 1.0, aggr_norm)
// where aggr_norm = (aggr - AGGR_MIN) / (1.0 - AGGR_MIN)
#define KP_SCALE_MIN        0.30f   // KP at closest → 30% of nominal
#define KD_SCALE_MIN        0.10f   // KD at closest → 10% of nominal (extra suppressed)

// ── Max servo step per frame (degrees), scaled by aggressiveness ─────────
#define MAX_STEP_FAR        12.0f   // deg/frame allowed when far (matches PID_OUT_CLAMP)
#define MAX_STEP_NEAR       2.5f    // deg/frame allowed when close

// ============================================================
// Pitch compensation config
// ============================================================
#define PITCH_COMP_SCALE    1.0f

// ============================================================
// SHM config
// ============================================================
#define SHM_NAME            "/yolo_shared_mem"
#define FRAME_POLL_USEC     33000   // ~30 Hz

// ============================================================
// Global pitch (written by MAVLink thread, read by main loop)
// ============================================================
static volatile uint32_t g_pitch_raw = 0;

static inline void pitch_set(float deg)
{
    uint32_t bits;
    memcpy(&bits, &deg, 4);
    __sync_lock_test_and_set(&g_pitch_raw, bits);
}

static inline float pitch_get(void)
{
    uint32_t bits = __sync_fetch_and_add((volatile uint32_t *)&g_pitch_raw, 0);
    float deg;
    memcpy(&deg, &bits, 4);
    return deg;
}

// Roll, stored the same way as pitch, used for distance tilt correction.
static volatile uint32_t g_roll_raw = 0;

static inline void roll_set(float deg)
{
    uint32_t bits;
    memcpy(&bits, &deg, 4);
    __sync_lock_test_and_set(&g_roll_raw, bits);
}

static inline float roll_get(void)
{
    uint32_t bits = __sync_fetch_and_add((volatile uint32_t *)&g_roll_raw, 0);
    float deg;
    memcpy(&deg, &bits, 4);
    return deg;
}

// ============================================================
// Globals for clean shutdown / run state
// ============================================================
static YoloData *shared_data  = NULL;
static int       shm_fd       = -1;
static int       serial_fd    = -1;
static int       px4_fd       = -1;
static volatile int g_running = 1;

// ============================================================
// Frame / PID state (persists across servo_lock()/servo_idle() calls)
// ============================================================
static YoloData g_snap;
static uint32_t g_last_frame_id  = UINT32_MAX;
static double   g_dt             = 0.033;
static double   g_last_frame_time;
static float    g_pitch_deg      = 0.0f;
static int      g_has_target     = 0;

static float g_servo_angle    = (float)SERVO_INIT;
static float g_pid_integral   = 0.0f;
static float g_pid_prev_err   = 0.0f;
static float g_filtered_error = 0.0f;

// ============================================================
// Timing helper
// ============================================================
static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// ============================================================
// Serial helpers
// ============================================================
static int serial_open(const char *port, speed_t baud, int rdonly)
{
    int flags = rdonly ? (O_RDONLY | O_NOCTTY) : (O_RDWR | O_NOCTTY | O_SYNC);
    int fd = open(port, flags);
    if (fd == -1)
    {
        perror("[SERIAL] open");
        return -1;
    }

    struct termios tty;
    memset(&tty, 0, sizeof(tty));
    tcgetattr(fd, &tty);

    cfsetospeed(&tty, baud);
    cfsetispeed(&tty, baud);

    tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
    tty.c_cflag |=  (CLOCAL | CREAD);
    tty.c_cflag &= ~(PARENB | PARODD);
    tty.c_cflag &= ~CSTOPB;
    tty.c_cflag &= ~CRTSCTS;
    tty.c_iflag &= ~(IXON | IXOFF | IXANY | IGNBRK);
    tty.c_lflag  = 0;
    tty.c_oflag  = 0;
    tty.c_cc[VMIN]  = 0;
    tty.c_cc[VTIME] = 5;

    tcsetattr(fd, TCSANOW, &tty);
    return fd;
}

static void servo_send(int fd, int angle)
{
    char cmd[16];
    int  len = snprintf(cmd, sizeof(cmd), "S%d\n", angle);
    if (write(fd, cmd, (size_t)len) == -1)
        perror("[SERVO] write");
}

// ============================================================
// Adaptive gain scheduling helper
// ============================================================
// Returns aggressiveness ∈ [AGGR_MIN, 1.0]
//   1.0 = far, full gains
//   AGGR_MIN = very close / low angle, maximum smoothing
//
static float compute_aggressiveness(float norm_height, float servo_angle_deg)
{
    // ── Size factor ─────────────────────────────────────────────────────
    float f_size;
    if (norm_height <= SIZE_THRESH_FAR)
        f_size = 1.0f;
    else if (norm_height >= SIZE_THRESH_NEAR)
        f_size = 0.0f;
    else
        f_size = 1.0f - (norm_height - SIZE_THRESH_FAR)
                        / (SIZE_THRESH_NEAR - SIZE_THRESH_FAR);

    // ── Angle factor ─────────────────────────────────────────────────────
    float f_angle;
    if (servo_angle_deg >= ANGLE_THRESH_HIGH)
        f_angle = 1.0f;
    else if (servo_angle_deg <= ANGLE_THRESH_LOW)
        f_angle = 0.0f;
    else
        f_angle = (servo_angle_deg - ANGLE_THRESH_LOW)
                  / (ANGLE_THRESH_HIGH - ANGLE_THRESH_LOW);

    // ── Weighted blend ───────────────────────────────────────────────────
    float aggr = W_SIZE * f_size + W_ANGLE * f_angle;
    if (aggr < AGGR_MIN) aggr = AGGR_MIN;
    if (aggr > 1.0f)     aggr = 1.0f;

    // ── Hard angle override (ceiling) ────────────────────────────────────
    // If the gimbal is in the low-angle danger zone, cap aggressiveness
    // hard regardless of what f_size computed.  A small/distant object at
    // low angle is still geometrically sensitive and must be damped.
    if (servo_angle_deg < ANGLE_HARD_CEIL_DEG &&
        aggr > ANGLE_HARD_CEIL_VAL)
        aggr = ANGLE_HARD_CEIL_VAL;

    return aggr;
}

// ============================================================
// MAVLink pitch reader thread
// ============================================================
static void *mavlink_thread(void *arg)
{
    (void)arg;

    px4_fd = serial_open(SERIAL_PORT_PX4, SERIAL_BAUD_PX4, /*rdonly=*/0);
    if (px4_fd < 0)
    {
        printf("[PX4]  Could not open %s — pitch compensation disabled\n",
               SERIAL_PORT_PX4);
        return NULL;
    }
    printf("[PX4]  MAVLink reader started on %s\n", SERIAL_PORT_PX4);

    mavlink_message_t msg;
    mavlink_status_t  status;
    uint8_t           byte;

    while (g_running)
    {
        if (read(px4_fd, &byte, 1) > 0)
        {
            if (mavlink_parse_char(MAVLINK_COMM_0, byte, &msg, &status))
            {
                if (msg.msgid == MAVLINK_MSG_ID_ATTITUDE)
                {
                    mavlink_attitude_t att;
                    mavlink_msg_attitude_decode(&msg, &att);
                    float pitch_deg = att.pitch * (180.0f / (float)M_PI);
                    float roll_deg  = att.roll  * (180.0f / (float)M_PI);
                    pitch_set(pitch_deg);
                    roll_set(roll_deg);
                }
            }
        }
    }

    close(px4_fd);
    px4_fd = -1;
    return NULL;
}

// ============================================================
// Distance sensor forwarding (ESP32 HC-SR04 -> PX4 DISTANCE_SENSOR)
// ============================================================
// NOTE: matches the ESP32 sketch's Serial.print("Distance: X cm") /
// "No echo" telemetry, sent over the same USB link already used for
// servo commands (SERIAL_PORT_SERVO).
#define MAV_SYS_ID_DISTANCE     2
#define MAV_COMP_ID_DISTANCE    MAV_COMP_ID_PERIPHERAL
#define DISTANCE_SENSOR_MIN_CM  2
#define DISTANCE_SENSOR_MAX_CM  400

// Pulls one complete text line off fd and, if it matches the ESP32's
// "Distance: <float> cm" telemetry line, fills *out_cm and returns 1.
// Any other line on the shared serial link (servo acks, "No echo",
// "Ready...", etc.) is silently skipped. Non-blocking given serial_fd's
// VMIN=0/VTIME config.
static int read_distance_line(int fd, float *out_cm)
{
    static char buf[64];
    static int  len = 0;
    char c;

    while (read(fd, &c, 1) == 1)
    {
        if (c == '\n' || c == '\r')
        {
            if (len == 0)
                continue;
            buf[len] = '\0';
            len = 0;

            const char *prefix = "Distance:";
            if (strncmp(buf, prefix, strlen(prefix)) == 0)
            {
                *out_cm = strtof(buf + strlen(prefix), NULL);
                return 1;
            }
            // "No echo" or any other status line — ignore.
            continue;
        }
        if (len < (int)sizeof(buf) - 1)
            buf[len++] = c;
    }
    return 0;
}

// Runs continuously alongside the main mission loop: reads distance
// samples pushed by the ESP32, applies roll/pitch tilt correction
// from PX4 ATTITUDE, and forwards each sample to PX4 as a
// DISTANCE_SENSOR MAVLink message.
static void *distance_forward_thread(void *arg)
{
    (void)arg;

    printf("[DIST]  Distance forwarding thread started\n");

    while (g_running)
    {
        if (serial_fd == -1 || px4_fd == -1)
        {
            usleep(50000);
            continue;
        }

        float raw_cm;
        if (!read_distance_line(serial_fd, &raw_cm))
        {
            usleep(1000);
            continue;
        }

        float roll  = roll_get()  * ((float)M_PI / 180.0f);
        float pitch = pitch_get() * ((float)M_PI / 180.0f);
        float tilt_factor = cosf(roll) * cosf(pitch);
        if (tilt_factor < 0.2f) tilt_factor = 0.2f;  // guard near 90° tilt

        float corrected_cm = raw_cm * tilt_factor;

        mavlink_message_t msg;
        uint8_t buf[MAVLINK_MAX_PACKET_LEN];

        static const float zero_quat[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        mavlink_msg_distance_sensor_pack(
            MAV_SYS_ID_DISTANCE, MAV_COMP_ID_DISTANCE, &msg,
            0,                              /* time_boot_ms, PX4 stamps it */
            DISTANCE_SENSOR_MIN_CM,
            DISTANCE_SENSOR_MAX_CM,
            (uint16_t)corrected_cm,
            MAV_DISTANCE_SENSOR_ULTRASOUND,
            0,                              /* id */
            MAV_SENSOR_ROTATION_PITCH_270,  /* facing down */
            UINT8_MAX,                      /* covariance: unknown */
            0.0f,                           /* horizontal_fov: unknown/unused */
            0.0f,                           /* vertical_fov: unknown/unused */
            zero_quat,                      /* quaternion: invalid/unused, per spec set to 0 */
            0                                /* signal_quality: 0 = unknown/unset */
        );

        int mlen = mavlink_msg_to_send_buffer(buf, &msg);
        if (write(px4_fd, buf, mlen) == -1)
            perror("[DIST] write");
    }

    return NULL;
}

// ============================================================
// Cleanup / signal handler
// ============================================================
static void cleanup(int sig)
{
    (void)sig;
    g_running = 0;
    printf("\n[INFO] Shutting down...\n");
    if (shared_data && shared_data != MAP_FAILED)
        munmap(shared_data, sizeof(YoloData));
    if (shm_fd    != -1) close(shm_fd);
    if (serial_fd != -1) close(serial_fd);
    if (px4_fd    != -1) close(px4_fd);
    exit(0);
}

// ============================================================
// Public API — used by main.c
// ============================================================

// Sets up signal handlers, MAVLink pitch thread, servo serial port,
// and maps the YOLO shared-memory segment.
static void mission_init(void)
{
    signal(SIGINT,  cleanup);
    signal(SIGTERM, cleanup);

    // Spawn MAVLink pitch reader thread
    pthread_t mav_tid;
    if (pthread_create(&mav_tid, NULL, mavlink_thread, NULL) != 0)
        perror("[WARN] pthread_create — MAVLink thread failed");
    else
        pthread_detach(mav_tid);

    // Spawn distance-sensor forwarding thread (ESP32 -> PX4)
    pthread_t dist_tid;
    if (pthread_create(&dist_tid, NULL, distance_forward_thread, NULL) != 0)
        perror("[WARN] pthread_create — distance thread failed");
    else
        pthread_detach(dist_tid);

    // Open servo serial port (ESP32)
    serial_fd = serial_open(SERIAL_PORT_SERVO, SERIAL_BAUD_SERVO, /*rdonly=*/0);
    if (serial_fd == -1)
    {
        printf("[SERVO] Could not open %s — errno %d: %s\n",
               SERIAL_PORT_SERVO, errno, strerror(errno));
        printf("[HINT]  Run: ls /dev/ttyUSB* /dev/ttyACM*\n");
        printf("[HINT]  Run: sudo usermod -aG dialout $USER  then reboot.\n");
        printf("[WARN]  Continuing without servo control.\n");
    }
    else
    {
        printf("[SERVO] Serial port %s opened at 115200 baud\n", SERIAL_PORT_SERVO);
        sleep(2);
        servo_send(serial_fd, SERVO_INIT);
        printf("[SERVO] Initial angle: %d\n", SERVO_INIT);
    }

    // Connect to shared memory
    const int SHM_SIZE = (int)sizeof(YoloData);

    shm_fd = shm_open(SHM_NAME, O_RDONLY, 0666);
    if (shm_fd == -1)
    {
        perror("[ERROR] Failed to connect to shared memory");
        printf("[HINT]  Start the Python YOLO sender first.\n");
        exit(1);
    }

    shared_data = (YoloData *)mmap(
        NULL, SHM_SIZE, PROT_READ, MAP_SHARED, shm_fd, 0
    );
    if (shared_data == MAP_FAILED)
    {
        perror("[ERROR] Memory mapping failed");
        close(shm_fd);
        exit(1);
    }

    printf("========================================\n");
    printf("  YOLO SHM Reader + Pitch Compensation\n");
    printf("  Adaptive Gain Scheduling ENABLED\n");
    printf("  Struct size : %d bytes\n", SHM_SIZE);
    printf("  SHM name    : %s\n", SHM_NAME);
    printf("========================================\n\n");

    g_last_frame_time = now_seconds();
}

// Blocks ~33ms (30 Hz poll rate), reads the latest SHM snapshot, and
// returns 1 if a *new* frame arrived (caller should act on it), or 0
// if nothing changed yet. Updates internal frame/target state used by
// target_visible(), servo_lock(), and servo_idle().
static int mission_wait_frame(void)
{
    usleep(FRAME_POLL_USEC);

    YoloData snap;
    memcpy(&snap, shared_data, sizeof(YoloData));

    if (snap.frame_id == g_last_frame_id)
        return 0;

    double now = now_seconds();
    double dt  = now - g_last_frame_time;
    g_last_frame_time = now;
    if (dt <= 0.0 || dt > 1.0)
        dt = 0.033;
    g_dt = dt;

    g_last_frame_id = snap.frame_id;
    g_snap          = snap;
    g_pitch_deg     = pitch_get();
    g_has_target    = (snap.label[0] != '\0' &&
                        strcmp(snap.label, "none") != 0);

    if (g_has_target)
    {
        printf(
            "[DETECTION] fid=%-10u Label: %-15s | "
            "X:%4d Y:%4d W:%4d H:%4d dt=%.1fms pitch=%.2f°\n",
            g_snap.frame_id, g_snap.label,
            g_snap.x, g_snap.y, g_snap.width, g_snap.height,
            g_dt * 1000.0, g_pitch_deg
        );
    }
    else
    {
        printf("[INFO] fid=%-10u No detection | pitch=%.2f° dt=%.1fms\n",
               g_snap.frame_id, g_pitch_deg, g_dt * 1000.0);
    }

    return 1;
}

// True if the most recently fetched frame has a valid target label.
static int target_visible(void)
{
    return g_has_target;
}

// Full adaptive PID lock-on: drives the servo toward the target using
// the latest snapshot, then applies pitch compensation on top.
static void servo_lock(void)
{
    if (serial_fd == -1)
        return;

    // ── 1. Normalise pixel error ──────────────────────────────
    float raw_error = (float)g_snap.y / FRAME_HALF_H;

    // ── 2. Low-pass filter ────────────────────────────────────
    g_filtered_error = (1.0f - LOW_PASS_ALPHA) * g_filtered_error
                      + LOW_PASS_ALPHA         * raw_error;

    // ── 3. Compute aggressiveness ──────────────────────────────
    // norm_height: object height as fraction of total frame height.
    float norm_height = (float)g_snap.height / (2.0f * FRAME_HALF_H);
    float aggr = compute_aggressiveness(norm_height, g_servo_angle);

    // aggr_norm ∈ [0,1]: 0 = at floor, 1 = fully aggressive
    float aggr_norm = (aggr - AGGR_MIN) / (1.0f - AGGR_MIN);

    // ── 4. Derive effective gains ──────────────────────────────
    float kp_eff = PID_KP * (KP_SCALE_MIN + (1.0f - KP_SCALE_MIN) * aggr_norm);
    float kd_eff = PID_KD * (KD_SCALE_MIN + (1.0f - KD_SCALE_MIN) * aggr_norm)
                          * aggr_norm;  // extra aggr factor → KD≈0 when close

    // ── 5. Adaptive deadband ────────────────────────────────────
    float deadband = DEADBAND_FAR + (DEADBAND_NEAR - DEADBAND_FAR)
                                   * (1.0f - aggr_norm);

    // ── 6. Apply deadband ────────────────────────────────────────
    float error = g_filtered_error;
    if (fabsf(error) < deadband)
        error = 0.0f;

    // ── 7. PID ────────────────────────────────────────────────────
    g_pid_integral += error * (float)g_dt;
    if (g_pid_integral >  PID_I_CLAMP) g_pid_integral =  PID_I_CLAMP;
    if (g_pid_integral < -PID_I_CLAMP) g_pid_integral = -PID_I_CLAMP;

    float derivative = (error - g_pid_prev_err) / (float)g_dt;
    g_pid_prev_err = error;

    float output = (kp_eff * error)
                 + (PID_KI * g_pid_integral)
                 + (kd_eff * derivative);

    // ── 8. Adaptive max step clamp ─────────────────────────────────
    float max_step = MAX_STEP_NEAR
                    + (MAX_STEP_FAR - MAX_STEP_NEAR) * aggr_norm;

    // Hard step lock at very low angles.
    if (g_servo_angle < ANGLE_STEP_LOCK_DEG &&
        max_step > ANGLE_STEP_LOCK_MAX)
        max_step = ANGLE_STEP_LOCK_MAX;

    if (output >  max_step) output =  max_step;
    if (output < -max_step) output = -max_step;

    // ── 9. Update lock angle ──────────────────────────────────────
    float new_locked = g_servo_angle + output;
    if (new_locked > (float)SERVO_MAX) new_locked = (float)SERVO_MAX;
    if (new_locked < (float)SERVO_MIN) new_locked = (float)SERVO_MIN;
    g_servo_angle = new_locked;

    // ── 10. Pitch compensation ─────────────────────────────────────
    float compensation = -g_pitch_deg * PITCH_COMP_SCALE;
    float cmd_f = g_servo_angle + compensation;

    if (cmd_f > (float)SERVO_MAX) cmd_f = (float)SERVO_MAX;
    if (cmd_f < (float)SERVO_MIN) cmd_f = (float)SERVO_MIN;

    int cmd_angle = (int)(cmd_f + 0.5f);

    static int last_cmd = SERVO_INIT;
    if (abs(cmd_angle - last_cmd) >= 2)
    {
        last_cmd = cmd_angle;
        servo_send(serial_fd, cmd_angle);
        printf(
            "[SERVO]  angle=%-3d (lock=%.1f comp=%+.1f) "
            "err=%.3f filt=%.3f out=%.2f "
            "aggr=%.2f kp=%.2f kd=%.3f db=%.3f step=%.1f dt=%.1fms\n",
            cmd_angle, g_servo_angle, compensation,
            raw_error, g_filtered_error, output,
            aggr, kp_eff, kd_eff, deadband, max_step,
            g_dt * 1000.0
        );
    }
}

// No target this frame: hold the current lock angle, reset PID
// transient state, and keep applying pitch compensation so the
// gimbal stays level.
static void servo_idle(void)
{
    g_pid_integral = 0.0f;
    g_pid_prev_err = 0.0f;

    if (serial_fd == -1)
        return;

    float compensation = -g_pitch_deg * PITCH_COMP_SCALE;
    float cmd_f = g_servo_angle + compensation;
    if (cmd_f > (float)SERVO_MAX) cmd_f = (float)SERVO_MAX;
    if (cmd_f < (float)SERVO_MIN) cmd_f = (float)SERVO_MIN;

    static int last_idle_cmd = SERVO_INIT;
    int cmd_angle = (int)(cmd_f + 0.5f);
    if (abs(cmd_angle - last_idle_cmd) >= 2)
    {
        last_idle_cmd = cmd_angle;
        servo_send(serial_fd, cmd_angle);
    }
}

// Unmaps SHM and closes file descriptors.
static void mission_shutdown(void)
{
    munmap(shared_data, sizeof(YoloData));
    close(shm_fd);
    if (serial_fd != -1) close(serial_fd);
}

#endif // MISSION_H
