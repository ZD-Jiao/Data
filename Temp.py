#!/usr/bin/env python3
"""Shadow Hand ROS 1 <-> serial bridge.

运行（先 source ROS/机器人工作空间，安装 python3-serial）：
    python3 23-Serial_BT.py
    python3 23-Serial_BT.py --port /dev/ttyACM0 --feedback-hz 50

所有帧：55 66 | LEN:u16 LE | TYPE:u8 | PAYLOAD | CRC:u16 LE | 66 55
LEN 只计算 PAYLOAD，包含时间戳，不包含 CRC；总帧长 LEN+9。
CRC-16/MODBUS: init=FFFF, reflected poly=A001, xorout=0000。
CRC 覆盖 LEN、TYPE、PAYLOAD 的原始字节，低字节先发送。
C1: 24*f32 度 + 5 个触觉记录 + u64 Unix 毫秒打包时间。
每个触觉记录：u8 M + M*(f32 X,Y,Z) + u8 T + T*f32 温度 + i8 status。
磁场/温度单位沿用 ROS 驱动；磁场从 ROS float64 转成 float32。
C2: 24*f32 度 + u64 发送端 Unix 毫秒时间 (104 字节)。
C3: u8 命令 + u64 发送端 Unix 毫秒时间 (9 字节)。
命令：00 stop, 01 open/home, 02 fist, 03 six, 04 ok, 05 thumb, 06 index。
关节顺序见 JOINT_NAMES，传感器顺序是 tactiles[0:5]。不实现坐标置零。

目标为最新值覆盖；STOP 清空旧目标，取消本程序的当前轨迹。
后续新 C2/手势可以恢复运动。时间戳解码保留，但不依赖两端时钟同步
过滤目标。C1 等待完整且未过期的关节数据；触觉缺失或过期时发送
5 组 M=0、T=0、status=-1 的记录，有效触觉数据到达后自动恢复。
轨迹直接使用 FollowJointTrajectory（与 SrHandCommander 相同的底层
接口），不逐帧调用 MoveIt 规划；检查 URDF 位置限位，但不做碰撞规划。
控制器必须已启动；本程序不切换控制器。串口断开时取消轨迹并退出。
STOP 是软件轨迹取消，不是硬件急停。手势来自同目录 UDF_Gesture.py。
"""

import argparse
import math
import struct
import sys
import threading
import time
import xml.etree.ElementTree as ET


JOINT_NAMES = tuple(
    "rh_" + finger + str(i)
    for finger, count in (("FFJ", 4), ("MFJ", 4), ("RFJ", 4),
                          ("LFJ", 5), ("THJ", 5), ("WRJ", 2))
    for i in range(1, count + 1)
)
COMMANDS = {0: "stop", 1: "open", 2: "fist", 3: "six", 4: "ok",
            5: "thumb", 6: "index"}
HEADER, TAIL = b"\x55\x66", b"\x66\x55"


def crc16_modbus(data):
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
    return crc


def encode_frame(kind, payload):
    body = struct.pack("<HB", len(payload), kind) + payload
    return HEADER + body + struct.pack("<H", crc16_modbus(body)) + TAIL


class FrameParser:
    """RX only: exact C2/C3 sizes bound memory and reject bogus lengths early."""

    def __init__(self, timeout=0.2):
        self.buffer = bytearray()
        self.timeout = timeout
        self.started = None
        self.rejected = 0

    def feed(self, data, now=None):
        now = time.monotonic() if now is None else now
        if self.started is not None and now - self.started > self.timeout:
            # Drop the stalled candidate's first byte; retain any later frame.
            del self.buffer[:1]
            self.started = None
            self.rejected += 1
        self.buffer.extend(data)
        frames = []
        while True:
            pos = self.buffer.find(HEADER)
            if pos < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer.endswith(b"\x55") else b""
                self.started = None
                break
            if pos:
                del self.buffer[:pos]
                self.started = None
            if self.started is None:
                self.started = now
            if len(self.buffer) < 5:
                break
            size, kind = struct.unpack_from("<HB", self.buffer, 2)
            if {0xC2: 104, 0xC3: 9}.get(kind) != size:
                del self.buffer[0]
                self.started = None
                self.rejected += 1
                continue
            total = size + 9
            if len(self.buffer) < total:
                break
            frame = bytes(self.buffer[:total])
            crc = struct.unpack_from("<H", frame, total - 4)[0]
            if frame[-2:] != TAIL or crc16_modbus(frame[2:-4]) != crc:
                del self.buffer[0]
                self.started = None
                self.rejected += 1
                continue
            frames.append((kind, frame[5:-4]))
            del self.buffer[:total]
            self.started = None
        return frames


def decode_command(kind, payload):
    if kind == 0xC2 and len(payload) == 104:
        values = struct.unpack("<24fQ", payload)
        if not all(math.isfinite(v) for v in values[:24]):
            raise ValueError("目标角度包含 NaN/Inf")
        return values[:24], values[24]
    if kind == 0xC3 and len(payload) == 9:
        command, stamp = struct.unpack("<BQ", payload)
        if command not in COMMANDS:
            raise ValueError("未知特殊命令: 0x%02X" % command)
        return command, stamp
    raise ValueError("命令类型或 Payload 长度错误")


def pack_feedback(angles, tactiles, stamp):
    if len(angles) != 24 or (tactiles is not None and len(tactiles) != 5):
        raise ValueError("反馈必须包含 24 个关节和 5 组触觉数据")
    if not all(math.isfinite(v) for v in angles):
        raise ValueError("关节反馈包含 NaN/Inf")
    result = bytearray(struct.pack("<24f", *angles))
    if tactiles is None:
        result.extend(b"\x00\x00\xff" * 5)  # M=0, T=0, status=-1
    for sensor in (() if tactiles is None else tactiles):
        magnetic, temperatures = sensor.magnetic_data, sensor.temperature_data
        if len(magnetic) > 255 or len(temperatures) > 255:
            raise ValueError("磁场点数/温度数量超过 uint8 范围")
        result.extend(struct.pack("<B", len(magnetic)))
        for point in magnetic:
            # Sensor NaN values are preserved; status is sent unchanged.
            result.extend(struct.pack("<fff", point.x, point.y, point.z))
        result.extend(struct.pack("<B", len(temperatures)))
        result.extend(struct.pack("<%df" % len(temperatures), *temperatures))
        result.extend(struct.pack("<b", sensor.status))
    result.extend(struct.pack("<Q", stamp))
    return bytes(result)


class CommandMailbox:
    """One pending target; cancellation cannot be overwritten by a newer target."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pending = None
        self.stopping = False

    def put(self, command):
        with self.lock:
            self.pending = command

    def stop(self):
        with self.lock:
            self.pending = None
            self.stopping = True

    def take(self):
        with self.lock:
            if self.stopping:
                self.stopping = False
                return True, None
            command, self.pending = self.pending, None
            return False, command


def load_joint_limits(description):
    limits = {}
    for joint in ET.fromstring(description).findall("joint"):
        name = joint.get("name")
        if name not in JOINT_NAMES:
            continue
        limit = joint.find("limit")
        if joint.get("type") == "continuous":
            limits[name] = (-math.inf, math.inf)
        elif limit is not None and "lower" in limit.attrib and "upper" in limit.attrib:
            lower, upper = float(limit.get("lower")), float(limit.get("upper"))
            if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
                raise ValueError("URDF 限位无效: " + name)
            limits[name] = lower, upper
    missing = set(JOINT_NAMES) - set(limits)
    if missing:
        raise ValueError("robot_description 缺少关节限位: " + ", ".join(sorted(missing)))
    return limits


def validate_target(angles, limits):
    if len(angles) != 24:
        raise ValueError("需要 24 个目标角度")
    result = {}
    for name, degrees in zip(JOINT_NAMES, angles):
        value = math.radians(degrees)
        lower, upper = limits[name]
        if not math.isfinite(value) or value < lower - 1e-6 or value > upper + 1e-6:
            raise ValueError("关节 %s 目标 %.3f 度越限" % (name, degrees))
        # Allow float32 conversion noise only, never clamp a real out-of-bounds target.
        result[name] = min(upper, max(lower, value))
    return result


class TrajectoryHand:
    """Nonblocking action interface; stop cancels only this bridge's own goals."""

    def __init__(self, ros, args):
        import actionlib
        from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
        from trajectory_msgs.msg import JointTrajectoryPoint
        self.ros = ros
        self.goal_type = FollowJointTrajectoryGoal
        self.point_type = JointTrajectoryPoint
        self.limits = load_joint_limits(ros.get_param(args.robot_description))
        configs = ros.get_param(args.controller_list)
        self.controllers = []
        covered = set()
        for config in configs:
            names = [n for n in config["joints"] if n in JOINT_NAMES]
            if not names:
                continue
            if len(names) != len(config["joints"]):
                raise ValueError("控制器混有非右手关节: " + config["name"])
            if covered.intersection(names):
                raise ValueError("右手关节出现在多个控制器中")
            covered.update(names)
            namespace = config.get("action_ns", "follow_joint_trajectory")
            path = config["name"].rstrip("/") + "/" + namespace.strip("/")
            client = actionlib.SimpleActionClient(path, FollowJointTrajectoryAction)
            if not client.wait_for_server(ros.Duration(args.server_timeout)):
                raise RuntimeError("轨迹 action 不可用: " + path)
            self.controllers.append((client, names))
        if covered != set(JOINT_NAMES):
            raise ValueError("控制器未覆盖全部 24 关节: " + ", ".join(sorted(set(JOINT_NAMES) - covered)))

    def send(self, target, duration):
        for client, names in self.controllers:
            goal = self.goal_type()
            goal.trajectory.joint_names = names
            point = self.point_type()
            point.positions = [target[name] for name in names]
            point.time_from_start = self.ros.Duration.from_sec(duration)
            goal.trajectory.points = [point]
            client.send_goal(goal, done_cb=self._done)

    def _done(self, state, result):
        # PREEMPTED/RECALLED are expected when following or stopping.
        if state in (4, 5, 9) or (result is not None and result.error_code != 0 and state == 3):
            self.ros.logwarn_throttle(1.0, "轨迹执行失败: state=%s result=%s" % (state, result))

    def stop(self):
        errors = []
        for client, _ in self.controllers:
            try:
                client.cancel_goal()
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError("取消轨迹失败: " + "; ".join(errors))


class SerialBridge:
    def __init__(self, ros, port, hand, args):
        from sensor_msgs.msg import JointState
        from sr_robot_msgs.msg import MSTAll
        import UDF_Gesture
        self.ros, self.port, self.hand, self.args = ros, port, hand, args
        self.gestures = {}
        for code, name in COMMANDS.items():
            if code:
                pose = getattr(UDF_Gesture, name)
                self.gestures[code] = validate_target([pose[n] for n in JOINT_NAMES], hand.limits)
        self.mailbox = CommandMailbox()
        self.done = threading.Event()
        self.failed = False
        self.state_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.shutdown_cancelled = False
        self.angles = self.tactiles = None
        self.joint_time = self.tactile_time = 0.0
        self.last_command_timestamp = None
        self.threads = []
        self.subscribers = [
            ros.Subscriber(args.joint_topic, JointState, self._joints, queue_size=1),
            ros.Subscriber(args.tactile_topic, MSTAll, self._tactile, queue_size=1),
        ]
        # Client shutdown hooks run before rospy closes publisher transports.
        ros.on_shutdown(self.request_stop)

    def _joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if not all(n in positions and math.isfinite(positions[n]) for n in JOINT_NAMES):
            self.ros.logwarn_throttle(2.0, "joint_states 缺少关节或包含无效值，忽略该消息")
            return
        with self.state_lock:
            self.angles = tuple(math.degrees(positions[n]) for n in JOINT_NAMES)
            self.joint_time = time.monotonic()

    def _tactile(self, msg):
        if len(msg.tactiles) != 5:
            self.ros.logwarn_throttle(2.0, "触觉消息必须包含 5 组传感器")
            return
        with self.state_lock:
            self.tactiles = msg.tactiles
            self.tactile_time = time.monotonic()

    def _receive(self):
        parser = FrameParser(self.args.frame_timeout)
        while not self.done.is_set():
            data = self.port.read(min(max(self.port.in_waiting, 1), 4096))
            frames = parser.feed(data)
            for kind, payload in frames:
                try:
                    command, stamp = decode_command(kind, payload)
                    self.last_command_timestamp = stamp
                    if kind == 0xC3 and command == 0:
                        # Serialize with dispatch: no already-dequeued target can
                        # start after this stop has been accepted.
                        with self.motion_lock:
                            self.mailbox.stop()
                        continue
                    if kind == 0xC2:
                        target = validate_target(command, self.hand.limits)
                        duration = self.args.follow_duration
                    else:
                        target = self.gestures[command]
                        duration = self.args.gesture_duration
                    self.mailbox.put((target, duration))
                except ValueError as exc:
                    self.ros.logwarn_throttle(1.0, "丢弃串口指令: %s" % exc)
            if parser.rejected:
                self.ros.logwarn_throttle(2.0, "串口坏帧/超时累计: %d" % parser.rejected)

    def _transmit(self):
        while not self.done.is_set():
            started = time.monotonic()
            with self.state_lock:
                angles, tactiles = self.angles, self.tactiles
                joint_age = started - self.joint_time
                tactile_age = started - self.tactile_time
            if angles is None or joint_age > self.args.state_timeout:
                self.ros.logwarn_throttle(2.0, "等待完整且未过期的关节数据，暂停 C1")
            else:
                if tactiles is None or tactile_age > self.args.state_timeout:
                    tactiles = None
                    self.ros.logwarn_throttle(2.0, "触觉数据缺失或过期，C1 使用 5 组空数据，status=-1")
                try:
                    frame = encode_frame(0xC1, pack_feedback(angles, tactiles, time.time_ns() // 1000000))
                except (ValueError, OverflowError, struct.error) as exc:
                    self.ros.logwarn_throttle(2.0, "无法编码 C1: %s" % exc)
                else:
                    # A partial write would leave a truncated frame on the wire;
                    # treat it as transport failure rather than interleave frames.
                    if self.port.write(frame) != len(frame):
                        raise IOError("串口写入不完整")
            self.done.wait(max(0, 1 / self.args.feedback_hz - (time.monotonic() - started)))

    def _control(self):
        while not self.done.is_set():
            with self.motion_lock:
                if self.done.is_set():
                    return
                stop, command = self.mailbox.take()
                if stop:
                    self.hand.stop()
                elif command is not None:
                    self.hand.send(*command)
            self.done.wait(1 / self.args.control_hz)

    def _guard(self, worker):
        try:
            worker()
        except Exception as exc:
            self.failed = True
            self.ros.logerr("串口桥线程失败: %s", exc)
            self.request_stop()
            self.ros.signal_shutdown(str(exc))

    def run(self):
        try:
            for worker in (self._receive, self._transmit, self._control):
                thread = threading.Thread(target=self._guard, args=(worker,), daemon=True)
                self.threads.append(thread)
                thread.start()
            while not self.ros.is_shutdown() and not self.done.wait(0.1):
                pass
        finally:
            self.close()

    def request_stop(self):
        """Cancel while ROS transport is alive; safe from any shutdown path."""
        self.done.set()
        with self.motion_lock:
            if self.shutdown_cancelled:
                return
            self.shutdown_cancelled = True
            self.mailbox.stop()
            try:
                self.hand.stop()
            except Exception as exc:
                self.failed = True
                self.ros.logerr("退出时取消轨迹失败: %s", exc)

    def close(self):
        self.request_stop()
        for thread in self.threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2)
        self.port.close()
        for subscriber in self.subscribers:
            subscriber.unregister()


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("必须是大于 0 的有限数值")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--feedback-hz", type=positive, default=50.0)
    parser.add_argument("--control-hz", type=positive, default=50.0)
    parser.add_argument("--follow-duration", type=positive, default=0.1, help="跟随目标到达时长，秒")
    parser.add_argument("--gesture-duration", type=positive, default=1.0)
    parser.add_argument("--state-timeout", type=positive, default=1.0, help="ROS 反馈最大年龄，秒")
    parser.add_argument("--frame-timeout", type=positive, default=0.2)
    parser.add_argument("--server-timeout", type=positive, default=10.0)
    parser.add_argument("--joint-topic", default="/joint_states")
    parser.add_argument("--tactile-topic", default="/rh/tactile")
    parser.add_argument("--robot-description", default="/robot_description")
    parser.add_argument("--controller-list", default="/move_group/controller_list")
    return parser.parse_args(argv)


def main():
    # --help works without ROS or pyserial; runtime dependencies load only here.
    cli = [arg for arg in sys.argv[1:] if ":=" not in arg]
    args = parse_args(cli)
    try:
        import rospy
        import serial
    except ImportError as exc:
        print("缺少依赖: %s。请 source ROS 工作空间并安装 python3-serial。" % exc, file=sys.stderr)
        return 1
    rospy.init_node("shadow_serial_bt")
    port = None
    hand = None
    try:
        hand = TrajectoryHand(rospy, args)
        port = serial.Serial(args.port, args.baud, bytesize=serial.EIGHTBITS,
                             parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                             timeout=0.02, write_timeout=0.5,
                             xonxoff=False, rtscts=False, dsrdtr=False, exclusive=True)
        port.reset_input_buffer()
        bridge = SerialBridge(rospy, port, hand, args)
        rospy.loginfo("串口桥启动: %s %d 8N1; C1 %.1f Hz", args.port, args.baud, args.feedback_hz)
        bridge.run()
        return 1 if bridge.failed else 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        rospy.logerr("串口桥退出: %s", exc)
        return 1
    finally:
        if port is not None:
            port.close()


if __name__ == "__main__":
    sys.exit(main())
