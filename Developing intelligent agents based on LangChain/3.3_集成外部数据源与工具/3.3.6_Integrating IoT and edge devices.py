import json
import os
import threading
import time
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
import paho.mqtt.client as mqtt

load_dotenv()


class EdgeDeviceStateStore:
    """线程安全的边缘设备状态缓存（模拟边缘网关维护的传感器与执行器状态）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = {
            "room_01": {
                "temperature_c": 26.8,
                "humidity_pct": 62.0,
                "ac_power": "OFF",
                "target_temp_c": 25.0,
                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "pump_01": {
                "flow_lpm": 12.4,
                "valve_open_pct": 40,
                "status": "RUNNING",
                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        }

    def get_device_state(self, device_id: str) -> dict:
        with self._lock:
            if device_id not in self._state:
                raise KeyError(f"未知设备 ID：{device_id}")
            return dict(self._state[device_id])

    def list_devices(self) -> list[str]:
        with self._lock:
            return list(self._state.keys())

    def apply_command(self, device_id: str, action: dict) -> dict:
        with self._lock:
            if device_id not in self._state:
                raise KeyError(f"未知设备 ID：{device_id}")
            current = self._state[device_id]
            current.update(action)
            current["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            return dict(current)


class MqttEdgeBridge:
    """MQTT 边缘桥接器：支持真实 Broker 连接，若无可用 Broker 则自动降级为本地模拟回环。"""

    def __init__(self, state_store: EdgeDeviceStateStore, broker_host: str = "localhost", broker_port: int = 1883) -> None:
        self.state_store = state_store
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.connected = False
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

        try:
            self.client.connect(self.broker_host, self.broker_port, keepalive=30)
            self.client.loop_start()
        except Exception:
            # 本地未启动 MQTT Broker 时自动进入离线模拟模式，保证示例可直接运行
            self.connected = False

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        self.connected = True
        client.subscribe("edge/+/telemetry")
        client.subscribe("edge/+/command")

    def _on_message(self, client, userdata, msg: mqtt.MQTTMessage) -> None:
        parts = msg.topic.split("/")
        if len(parts) < 3:
            return
        device_id = parts[1]
        channel = parts[2]
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except json.JSONDecodeError:
            return

        if channel in ("telemetry", "command") and isinstance(payload, dict):
            self.state_store.apply_command(device_id, payload)

    def publish_command(self, device_id: str, payload: dict) -> str:
        topic = f"edge/{device_id}/command"
        raw_payload = json.dumps(payload, ensure_ascii=False)
        if self.connected:
            self.client.publish(topic, raw_payload, qos=1)
            mode_info = f"已通过 MQTT 发布至 {topic}"
        else:
            # 离线模拟模式：直接更新边缘状态缓存
            self.state_store.apply_command(device_id, payload)
            mode_info = f"MQTT Broker 未连接，已在本地边缘模拟执行（主题：{topic}）"

        updated = self.state_store.get_device_state(device_id)
        return f"{mode_info}。最新状态：{json.dumps(updated, ensure_ascii=False)}"


state_store = EdgeDeviceStateStore()
mqtt_bridge = MqttEdgeBridge(state_store=state_store)


@tool
def get_edge_device_status(device_id: str) -> str:
    """查询指定边缘设备的当前遥测与运行状态。可用 device_id：room_01、pump_01。"""
    try:
        data = state_store.get_device_state(device_id.strip())
        return json.dumps(data, ensure_ascii=False)
    except KeyError as exc:
        return f"查询失败：{exc}。当前可用设备：{state_store.list_devices()}"


@tool
def control_air_conditioner(device_id: str, power: str | None = None, target_temp_c: float | None = None) -> str:
    """控制房间空调开关（ON/OFF）与目标温度（16.0~30.0 摄氏度）。"""
    if device_id != "room_01":
        return "控制失败：空调控制工具仅适用于 room_01。"

    command: dict = {}
    if power is not None:
        normalized_power = power.strip().upper()
        if normalized_power not in ("ON", "OFF"):
            return "控制失败：power 仅允许 'ON' 或 'OFF'。"
        command["ac_power"] = normalized_power

    if target_temp_c is not None:
        # 安全边界约束：防止异常温度设定
        if not (16.0 <= target_temp_c <= 30.0):
            return "安全拦截：目标温度必须在 16.0°C 至 30.0°C 之间。"
        command["target_temp_c"] = float(target_temp_c)

    if not command:
        return "控制失败：未提供有效的 power 或 target_temp_c 参数。"

    return mqtt_bridge.publish_command(device_id, command)


@tool
def adjust_water_valve(device_id: str, valve_open_pct: int) -> str:
    """调节水泵阀门开度（0~100 的整数百分比）。注意：开度超过 80% 属于高流量动作，需谨慎评估。"""
    if device_id != "pump_01":
        return "控制失败：阀门调节仅适用于 pump_01。"
    if not isinstance(valve_open_pct, int) or not (0 <= valve_open_pct <= 100):
        return "控制失败：valve_open_pct 必须是 0 到 100 之间的整数。"
    # 关键控制安全阀：高开度限制
    if valve_open_pct > 80:
        return "安全拦截：阀门开度超过 80% 存在超压/溢流风险，已拦截自动执行，请改为 <= 80 或经人工审批。"

    return mqtt_bridge.publish_command(device_id, {"valve_open_pct": valve_open_pct})


def build_edge_llm(backend: str = "qwen"):
    """
    构建推理模型：
    - backend='qwen'：使用通义千问（百炼 OpenAI 兼容接口，需配置 LLM_API_KEY 或 DASHSCOPE_API_KEY）
    - backend='ollama'：使用边缘本地 Ollama 模型（需本地启动 ollama 服务并拉取支持 tool calling 的模型）
    """
    if backend == "qwen":
        api_key = (os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("请先在环境变量或 .env 中设置 LLM_API_KEY（或 DASHSCOPE_API_KEY）。")
        return ChatOpenAI(
            model="qwen-plus",
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=0,
        )

    if backend == "ollama":
        return ChatOllama(
            model="qwen2.5:7b",
            temperature=0,
        )

    raise ValueError(f"不支持的模型后端：{backend}，可选 'qwen' 或 'ollama'")


def build_iot_agent(backend: str = "qwen"):
    llm = build_edge_llm(backend=backend)
    system_prompt = (
        "你是一个边缘物联网设备运维与控制助手。\n"
        "工作规范：\n"
        "1. 涉及设备状态判断或控制前，先调用 get_edge_device_status 获取最新状态。\n"
        "2. 严格遵守工具参数与安全边界，若工具返回安全拦截或报错，请向用户清晰说明原因。\n"
        "3. 最终用简洁、准确的中文向用户汇报设备状态与执行结果。"
    )
    return create_agent(
        model=llm,
        tools=[get_edge_device_status, control_air_conditioner, adjust_water_valve],
        system_prompt=system_prompt,
    )


def main() -> None:
    # 可切换为 "ollama" 使用边缘本地模型
    agent = build_iot_agent(backend="qwen")

    test_prompts = [
        "查看 room_01 的当前温湿度和空调状态；如果温度高于 26°C，帮我打开空调并把目标温度设为 24°C。",
        "把 pump_01 的阀门开度调到 90%。",
    ]

    for prompt in test_prompts:
        print("=" * 60)
        print("用户指令：", prompt)
        result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
        print("助手回复：", result["messages"][-1].content)


if __name__ == "__main__":
    main()