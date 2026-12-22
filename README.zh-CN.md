# NCPR · 对话式音乐推荐系统

[English](README.md) · **简体中文** &nbsp; | &nbsp; [▶ 31 秒演示视频（MP4）](https://raw.githubusercontent.com/zlxxlz1026/NCPR/main/assets/ncpr-demo.mp4) · [系统架构](#系统架构) · [本地运行](#本地运行)

想听摇滚，但推荐的歌手一个都不喜欢？直接告诉机器人就行。**NCPR** 是一个在浏览器里聊天找歌手和乐队的推荐系统。每次收到回复，它都会决定是再问一个音乐偏好，还是推荐一组歌手，每组最多 10 个。

[![用户从摇滚开始，喜欢另类和独立音乐，不喜欢流行音乐。用户拒绝第一批推荐后，机器人接着询问是否喜欢 vocalist。](assets/5-2.png)](assets/ncpr-demo.mp4)

在[这段对话的后半程](assets/5-3.png)，用户拒绝了包含 Pixies 和 Paramore 的第一批推荐。机器人接着问了几个问题，了解到用户喜欢唱作人和民谣。下一批推荐里出现了 The White Stripes 和 Jeff Buckley。

## 用户的回答如何影响下一轮？

| 用户反馈 | 系统如何处理 |
| --- | --- |
| “我喜欢独立音乐。” | 在当前候选中保留带有 **indie** 标签的歌手，再寻找相关标签来提问。 |
| “我不喜欢流行音乐。” | 记下这次拒绝，不再追问 **pop**。一位歌手可能有多个标签，仍有机会被推荐。 |
| “这里面没有我喜欢的。” | 如果还有其他候选，就跳过刚推荐的这一批。系统可能先追问，再给出新名单。 |
| 回复含义不明确 | 请用户再确认一次，暂不推进推荐流程。 |

[对话引擎](NCPR/RL/env_dialogue.py)优先询问能把候选歌手分成规模相近的两组的标签，再根据用户已接受的标签给歌手打分。[深度 Q 网络](NCPR/RL_model.py)根据交互历史和剩余候选数量，在**继续提问**和**给出推荐**之间做选择。默认对话上限为 15 轮。

<details>
<summary>看一次自动测试 · 第 7 步如何命中目标歌手 4388</summary>

[测试模式](NCPR/RL/env_load_user.py)从指定用户的历史记录中抽取目标歌手，并模拟用户的回复。这个例子里，用户 18 从标签 13 开始。经过六次提问，系统在第七步给出的名单中包含了目标歌手 4388。

| [初始状态](assets/5-5.png) | [推荐成功](assets/5-6.png) |
| --- | --- |
| ![用户 18 的目标歌手是 4388，初始标签为 13](assets/5-5.png) | ![第七步的推荐列表中出现了 4388](assets/5-6.png) |

也可以查看[到达轮次上限仍未命中的例子](assets/5-7.png)。

</details>

## 系统架构

```mermaid
sequenceDiagram
    participant UI as 浏览器
    participant Go as Go / Beego
    participant Py as Python 会话线程
    participant RL as 对话引擎
    UI->>Go: WebSocket 消息
    Go->>Py: 带用户名的 UDP 事件
    Py->>RL: 初始标签或本轮反馈
    RL-->>Py: 下一个问题或排好序的歌手名单
    Py-->>Go: 带用户名的 UDP 回复
    Go-->>UI: WebSocket 回复
```

- **浏览器**　[聊天页面](CRS/static/js/chatRoom.js)通过 `/chatRoom/WS?name=…` 建立 WebSocket 连接，收到消息后更新聊天记录。
- **Go 服务**　[会话控制器](CRS/controllers/chatRoom.go)从本地 UDP 端口 `10001` 把事件发给监听 `127.0.0.1:8888` 的 Python 服务，再按用户名转发回复。同时体验时请使用不同的用户名。
- **Python 服务**　[会话服务](NCPR/personal_server.py)为新加入的用户创建线程。各线程从自己的队列中取出消息，只处理用户名匹配的事件。用户给出初始标签后，服务会判断后续回复是肯定、否定还是中性。

<details>
<summary>查看消息格式，在本地验证一次 UDP 收发</summary>

Go 发给 Python 的消息包含 `type`、`name` 和 `message`。其中 `1` 表示加入，`0` 表示聊天，`2` 表示退出。Python 返回 `name` 和 `msg`，Go 将其封装成类型为 `4` 的 WebSocket 消息。

在仓库根目录运行下面的 Python 3 示例，即可通过本机临时端口测试 [UDP 通信模块](NCPR/zlx_socket.py)。示例使用固定回复，无需模型、数据集或外部服务。

```bash
python3 -B - <<'PY'
import json
import socket
from NCPR.zlx_socket import ServerSocket

server = ServerSocket(0, "127.0.0.1", "udp")
server.server_socket.settimeout(2)
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
    client.settimeout(2)
    event = {"type": 0, "name": "alex", "message": "13"}
    client.sendto(json.dumps(event).encode(), server.server_socket.getsockname())
    received, peer = server.listen()
    assert received == event
    reply = {"name": received["name"], "msg": "Do you like indie?"}
    server.udp_handle_send(peer, json.dumps(reply))
    assert json.loads(client.recv(1024)) == reply
print("UDP round trip OK")
PY
```

</details>

## 本地运行

[演示视频](assets/ncpr-demo.mp4)录制于早期版本。仓库包含网页客户端、Go 服务、Python 推荐代码和部分 [FM 嵌入文件](NCPR/FM_tmp_train_res/FM-model-embeds)。**运行完整系统还需要补齐数据和策略模型，并修正模型加载接口。**

| 组件 | 准备工作 |
| --- | --- |
| Go 网页服务 | 在 [CRS](CRS) 目录下配置 `chatRoom-master` 导入路径、Beego（`github.com/astaxie/beego`）和 Gorilla WebSocket。仓库未提供 `go.mod`。 |
| Python 服务 | 准备 PyTorch、NumPy、tkinter、pandas、Requests 和百度 NLP 客户端 `aip`。启动 Python 服务前，请在运行环境中设置 `BAIDU_NLP_APP_ID`、`BAIDU_NLP_API_KEY` 和 `BAIDU_NLP_SECRET_KEY`。[情感分析客户端](NCPR/EmotionalAnalysis/emotional_analysis.py)初始化时会检查这三项。 |
| Last.fm 数据 | 以 `NCPR/` 为工作目录，准备 `tmp/last_fm/kg.pkl` 和 `tmp/last_fm/dataset.pkl`，在 `data/lastfm/Map_data/` 下放置 `tag_2_name.json` 和 `index_2_name.json`。测试模式还会从[配置的数据目录](NCPR/utils.py)读取 `UI_Interaction_data/review_dict_test.json`。 |
| 模型文件 | 默认读取 `tmp/last_fm/FM-model-embeds/embeds-epoch-245.pkl` 和 `tmp/last_fm/RL-agent/` 下第 48000 轮的策略模型。需将嵌入文件的加载路径指向仓库中对应的文件，另行准备策略模型。 |
| 模型加载 | [Agent.load_model](NCPR/RL_model.py) 要求传入 `hyper` 和 `method`，但[调用方](NCPR/personal_server.py)没有传入，底层的[加载函数](NCPR/utils.py)也不接收这两个参数。加载策略模型前需要统一这三处的参数。 |

完成以上准备后，在两个终端中分别进入 `NCPR/` 和 `CRS/`，先运行 `python3 personal_server.py`，再运行 `go run main.go`。浏览器打开 `http://127.0.0.1:9998/`。

- **聊天模式**　用 `alex` 这样的名字进入，第一条消息发送本地映射表中的数字标签 ID。视频里可以直接输入 `rock`，当前版本会把第一条消息解析为整数。
- **测试模式**　输入测试数据中存在的用户 ID，取值范围为 `1` 到 `1799`。服务会自动完成一轮会话，并返回每一步的记录。
