写一个python程序23-Serial_BT.py，用于读取关节角度、传感器数据，发送到串口；同时接收控制关节的指令。
串口波特率是921600，8N1，串口是ttyACM0
Linux_Shadow发给串口的消息格式：
0x55 0x66 MSG_LEN(2byte, unit16小端) TYPE_Hand_CMD(1byte) 
所有关节角度+所有传感器数据 时间戳 CRC16 0x66 0x55
关节角度：floate32，小端，单位度
时间戳采用小端序，8字节uint64，毫秒，PC时间
传感器数据：磁场点数量:uint8；每个磁场点依次发送 X、Y、Z：各 float32（小端）；温度数量:uint8；每个温度值：float32（小端）；状态：int8

MSG_LEN = Payload长度，不包含帧头、MSG_LEN自身、TYPE_Hand_CMD和帧尾
TYPE_Hand_CMD = C1

获取关节角度参考10-joint_state_subscriber.py
获取传感器数据参考7-sensor_subscriber.py

Linux_Shadow接收串口的消息格式：
0x55 0x66 MSG_LEN(2byte, unit16小端) TYPE_Hand_CMD(1byte) 
所有关节角度(小端，数据格式) 时间戳 CRC16 0x66 0x55
MSG_LEN = Payload长度，不包含帧头、MSG_LEN自身、TYPE_Hand_CMD和帧尾
TYPE_Hand_CMD = C2
时间戳采用小端序，8字节uint64，毫秒，PC时间
用于持续发送角度实时跟随

Linux_Shadow接收串口的特殊命令：
0x55 0x66 MSG_LEN(2byte, unit16小端) TYPE_Hand_CMD(1byte) 
特殊命令 时间戳 CRC16 0x66 0x55
MSG_LEN = Payload长度，不包含帧头、MSG_LEN自身、TYPE_Hand_CMD和帧尾
TYPE_MOTOR_CMD = C3
时间戳采用小端序，8字节uint64，毫秒，PC时间
特殊命令：置零（当前坐标设为0）；停止运动并清空队列；回到原点等
特殊命令：停止并清空队列(0x00)，open (0x01), fist (0x02), six (0x03), ok (0x04), thumb (0x05), index (0x06)，（open就是回原点）剩下的后面再增加

参考UDF_Gesture.py, 1-move_to_target.py
