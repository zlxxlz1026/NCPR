# NCPR · Conversational music recommendations

**English** · [简体中文](README.zh-CN.md) &nbsp; | &nbsp; [▶ 31-second demo (MP4)](https://raw.githubusercontent.com/zlxxlz1026/NCPR/main/assets/ncpr-demo.mp4) · [Architecture](#architecture) · [Local setup](#local-setup)

Start with a genre, answer a few questions, and tell the bot when a whole list misses the mark. **NCPR** is a web app that recommends artists and bands. After each reply, it decides whether to ask about another music tag or suggest up to ten artists.

[![A listener starts with rock, likes alternative and indie, rejects pop, then turns down the first list of artists. The bot follows up about vocalists.](assets/5-2.png)](assets/ncpr-demo.mp4)

In [this conversation](assets/5-3.png), the listener turns down a list that includes Pixies and Paramore. The bot asks about vocalists, singer-songwriters and folk, then comes back with a new list that includes The White Stripes and Jeff Buckley.

## What changes after a reply?

| Listener feedback | What the bot does next |
| --- | --- |
| “I like indie.” | Keeps artists tagged with **indie** from the current pool and looks for related tags to ask about. |
| “No, I don't like pop.” | Records the rejection and takes **pop** out of the question pool. An artist with several tags can still be a match. |
| “None of these.” | Skips the suggested batch if more candidates remain. The bot can ask another question before showing the next list. |
| An unclear answer | Asks for clarification without advancing the recommendation policy. |

The [dialogue engine](NCPR/RL/env_dialogue.py) ranks questions by how well a tag splits the remaining artists. It scores artists against the tags the listener has accepted. A [deep Q-network](NCPR/RL_model.py) chooses between **ask** and **recommend** using the turn history and candidate count. The default turn limit is 15.

<details>
<summary>See a test session · How the bot found artist 4388 in seven steps</summary>

The [test mode](NCPR/RL/env_load_user.py) picks a target from a known user's listening history and simulates their replies. In this run, user 18 starts with tag 13. After six questions, the seventh action recommends a list containing the target, artist 4388.

| [Initial state](assets/5-5.png) | [Successful recommendation](assets/5-6.png) |
| --- | --- |
| ![User 18 starts with target artist 4388 and tag 13](assets/5-5.png) | ![The seventh action returns artist 4388](assets/5-6.png) |

[Another session reaches the turn limit](assets/5-7.png) without finding the target.

</details>

## Architecture

```mermaid
sequenceDiagram
    participant UI as Browser
    participant Go as Go / Beego
    participant Py as Python worker
    participant RL as Dialogue engine
    UI->>Go: WebSocket message
    Go->>Py: UDP event with listener name
    Py->>RL: Initial tag or feedback
    RL-->>Py: Next question or ranked artists
    Py-->>Go: UDP reply with listener name
    Go-->>UI: WebSocket reply
```

- **Browser** · The [chat client](CRS/static/js/chatRoom.js) opens `/chatRoom/WS?name=…` and renders messages as they arrive.
- **Go** · The [chat controller](CRS/controllers/chatRoom.go) forwards events from UDP port `10001` to Python on `127.0.0.1:8888`. It routes replies by name, so use distinct names for simultaneous sessions.
- **Python** · The [personal server](NCPR/personal_server.py) starts a worker on join. Each worker reads its queue and handles messages matching its listener's name. The server interprets follow-up replies as positive, negative or neutral.

<details>
<summary>Message format and a local UDP check</summary>

Go sends the fields `type`, `name` and `message` to Python. Event types are `1` for join, `0` for chat and `2` for leave. Python replies with `name` and `msg`. Go wraps the reply as a type `4` WebSocket message.

From the repository root, run this Python 3 example to check the [UDP adapter](NCPR/zlx_socket.py) on a temporary loopback port. It uses a fixed reply and needs no model, dataset or external service.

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

## Local setup

The [recording](assets/ncpr-demo.mp4) shows an earlier build. The current checkout includes the web client, Go service, Python recommendation code and [FM embeddings](NCPR/FM_tmp_train_res/FM-model-embeds). **Running the full app requires additional data and a checkpoint loader fix.**

| Component | What to prepare |
| --- | --- |
| Go web service | Resolve the `chatRoom-master` imports in [CRS](CRS) with Beego (`github.com/astaxie/beego`) and Gorilla WebSocket. No `go.mod` is included. |
| Python service | Use a Python environment with PyTorch, NumPy, tkinter, pandas, Requests and Baidu's `aip` NLP client. Before starting the Python service, set `BAIDU_NLP_APP_ID`, `BAIDU_NLP_API_KEY` and `BAIDU_NLP_SECRET_KEY` in its environment. The [sentiment client](NCPR/EmotionalAnalysis/emotional_analysis.py) requires all three. |
| Last.fm data | Relative to `NCPR/`, provide `tmp/last_fm/kg.pkl`, `tmp/last_fm/dataset.pkl` and the files `tag_2_name.json` and `index_2_name.json` in `data/lastfm/Map_data/`. Test mode also reads `UI_Interaction_data/review_dict_test.json` under the [configured data directory](NCPR/utils.py). |
| Model files | The defaults expect `tmp/last_fm/FM-model-embeds/embeds-epoch-245.pkl` and a matching epoch-48000 policy under `tmp/last_fm/RL-agent/`. Point the loader at the bundled embeddings. The policy checkpoint is missing. |
| Checkpoint loading | [Agent.load_model](NCPR/RL_model.py) requires `hyper` and `method`. The [caller](NCPR/personal_server.py) omits them and the [loader](NCPR/utils.py) does not accept them. Align the three signatures before loading the policy. |

Once those prerequisites are met, start `python3 personal_server.py` from `NCPR/` and `go run main.go` from `CRS/` in separate terminals. Open `http://127.0.0.1:9998/`.

- **Chat** · Enter a name such as `alex`. For the first message, send a numeric tag ID from the local map. The recording uses `rock` directly, but this version parses the first message as an integer.
- **Test session** · Enter a user ID between `1` and `1799` that exists in the test data. The server runs the session automatically and returns its trace.
