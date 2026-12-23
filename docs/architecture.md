# 構成とインターフェース

並列に開発するための取り決め。ここにある型・関数名・保存場所を変える場合は、実装者の判断で変えず、理由を付けて報告する。

## 1. 環境

- Python 3.13、`uv` で管理。パッケージ名は `womomine`、`src/` 配置。
- 主な依存: numpy、scipy、shapely、protobuf、zstandard、matplotlib、pytest、ruff。TensorFlowと `waymo-open-dataset` は使わない。
- テストは `uv run pytest`、静的検査は `uv run ruff check`。どちらも通った状態でコミットする。
- テストはNASやローカルのデータがなくても通ること。実データを使うテストには `@pytest.mark.data` を付け、データがなければスキップする。

## 2. データの場所

| 内容 | 場所 |
|---|---|
| 元データ（読み取り専用） | `/mnt/nas_ro/{training,validation,validation_interactive}` |
| 作業データの根 | 環境変数 `WOMOMINE_DATA`。既定は `/home/user/projects/womo_mine/data` |
| 圧縮保存 | `$WOMOMINE_DATA/cache/<split>/<shard番号5桁>.wmc` |
| 信号補正データ | `$WOMOMINE_DATA/signals/<split>/` |
| 検出結果 | `$WOMOMINE_DATA/events/<実行名>/<split>/<shard番号5桁>.jsonl` |
| 評価 | `$WOMOMINE_DATA/eval/<評価名>/` |

- `data/` はGitに入れない。WOMD由来のデータや画像もコミットしない。
- キャッシュは1シーン平均約30 KB（実測）。全データでも約10 GBの見込みで、すべてローカルに置ける。
- ローカルの空きは約63 GB。`$WOMOMINE_DATA` の合計は40 GB以下とし、常に15 GB以上の空きを残す。
- NASは約8.5 MB/sと遅い。同じシャードを何度も読まず、同時読み込みは2本までにする。

### 分割

| 用途 | シャード |
|---|---|
| 開発・調整 | `training` のみ |
| 最終評価 | `validation`。00060は事前調査で使ったため除く |
| 補助確認 | `validation_interactive` |

調整中に `validation` の事例を見ない、統計を取らない。

## 3. 型（`womomine/types.py`）

座標はSDCの `current_time_index` 時点の位置を原点とする平行移動のみ。回転はしない。長さはm、角度はrad、時刻はステップ番号（0〜90、10 Hz）。

```python
class AgentType(IntEnum): UNSET=0; VEHICLE=1; PEDESTRIAN=2; CYCLIST=3; OTHER=4
class LaneType(IntEnum): UNDEFINED=0; FREEWAY=1; SURFACE_STREET=2; BIKE_LANE=3
class SignalState(IntEnum):  # WOMDの値をそのまま使う
    UNKNOWN=0; ARROW_STOP=1; ARROW_CAUTION=2; ARROW_GO=3
    STOP=4; CAUTION=5; GO=6; FLASHING_STOP=7; FLASHING_CAUTION=8

@dataclass
class Agents:            # N = 全エージェント数
    ids: np.ndarray      # (N,) int64
    types: np.ndarray    # (N,) int8
    valid: np.ndarray    # (N,91) bool
    xy: np.ndarray       # (N,91,2) float32。無効時はNaN
    heading: np.ndarray  # (N,91) float32
    vel: np.ndarray      # (N,91,2) float32
    size: np.ndarray     # (N,2) float32。有効時刻の長さ・幅の中央値

@dataclass
class Lane:
    id: int; type: LaneType; speed_limit_mps: float | None; interpolating: bool
    centerline: np.ndarray            # (P,2) float32
    entry_lanes: list[int]; exit_lanes: list[int]
    left_neighbors: list[LaneNeighbor]; right_neighbors: list[LaneNeighbor]

@dataclass
class LaneNeighbor: lane_id: int; self_start: int; self_end: int; nbr_start: int; nbr_end: int

@dataclass
class MapData:
    lanes: dict[int, Lane]
    stop_signs: list[StopSign]        # lane_ids, position
    crosswalks: dict[int, np.ndarray] # (P,2)
    driveways: dict[int, np.ndarray]
    road_edges: list[np.ndarray]
    road_lines: list[RoadLine]        # type, polyline

@dataclass
class Signals:                        # K = 記録のあるレーン数
    lane_ids: np.ndarray              # (K,) int64
    state: np.ndarray                 # (K,91) int8。記録なしは -1
    stop_point: np.ndarray            # (K,2) float32

@dataclass
class Scenario:
    scenario_id: str; split: str; shard: int; index: int
    origin: np.ndarray                # (3,) float64。元座標への復元用
    current_time_index: int; sdc_index: int
    ttp_indices: list[int]            # tracks_to_predict
    objects_of_interest: list[int]    # エージェントID
    agents: Agents; map: MapData; signals: Signals
```

`subject_indices(scenario)` は、SDCと車両のTTPを重複なしで返す。全期間の最大速度が1 m/s未満のものは除く。

## 4. モジュール

| モジュール | 公開するもの | 担当 |
|---|---|---|
| `io.womd` | `iter_scenarios(path, split, shard) -> Iterator[Scenario]` | T1 |
| `io.cache` | `write_cache(scenarios, path)`、`iter_cache(path)`、`load_scenario(split, shard, index)` | T1 |
| `synth` | 人工シーンの生成 | T1 |
| `kinematics` | 補間、速さ、縦加速度、向き付き矩形 | T1 |
| `lanes` | `LaneGraph(map)`、`match_lanes(scenario, agent_index) -> LaneTrack` | T2 |
| `conflict` | `find_conflicts(scenario, subject, ...) -> list[Conflict]` | T3 |
| `behavior` | 停止・減速の区間、仮想軌跡、`yield_evidence`、必要減速度 | T3 |
| `viz` | `render_case(scenario, subject, opponents, ...) -> Path`、`describe_case(...) -> str` | T4 |
| `signals` | `classify_signal_control(...)`、補正データの読み込み | T5 |
| `detectors.<id>` | `detect(ctx: ScenarioContext) -> list[Event]` | イベントごと |
| `events` | `Event`、重複整理、JSON Lines入出力 | T5 |
| `run` | 並列実行のコマンド | T5 |

```python
@dataclass
class LaneTrack:
    lane_id: np.ndarray   # (91,) int64。レーン外は -1
    s: np.ndarray         # (91,) float32。そのレーン上の進行距離
    d: np.ndarray         # (91,) float32。中心線からの横ずれ。左が正
    heading_error: np.ndarray  # (91,)
    sequence: list[tuple[int, int, int]]  # (lane_id, 開始, 終了)

class ConflictKind(StrEnum): CROSSING; MERGING; ONCOMING; FOLLOWING; OTHER

@dataclass
class Conflict:
    subject: int; opponent: int       # agentsの添字
    kind: ConflictKind; realized: bool
    region: np.ndarray                # 競合領域の多角形 (P,2)
    subject_enter: float | None; subject_exit: float | None     # ステップ番号
    opponent_enter: float | None; opponent_exit: float | None
    pet: float | None                 # 秒。先に通った側の退出から後の側の進入まで
    first: Literal["subject", "opponent"] | None
```

### T2: レーンの公開インターフェース（`lanes.py`）

```python
class TurnType(StrEnum): STRAIGHT; LEFT; RIGHT; UTURN

@dataclass
class CandidatePath:
    points: np.ndarray        # (P,2)。現在位置から前方への折れ線
    lane_ids: list[int]       # 通るレーン。レーン外の直進延長なら空
    source: Literal["observed", "lane", "straight"]

class LaneGraph:
    def turn_type(self, lane_id: int) -> TurnType          # レーン形状の累積の向き変化から
    def is_intersection_lane(self, lane_id: int) -> bool   # 他レーンと交差する接続レーン
    def intersection_of(self, lane_id: int) -> int | None  # 交差点の番号（接続レーンの集まり）
    def approach_exits(self, lane_id: int) -> set[TurnType] # その進入レーンから出られる向き
    def is_dedicated_left(self, lane_id: int) -> bool      # 出口がLEFT（とUTURN）だけの進入レーン
    def merge_points(self) -> list[MergePoint]             # B2の候補。交差点内は除く
    def project(self, lane_id: int, xy) -> tuple[float, float]           # (s, d)
    def point_at(self, lane_id: int, s: float) -> tuple[np.ndarray, float] # (xy, heading)

def future_paths(scenario, graph, track: LaneTrack, agent: int, t: int,
                 horizon_m: float = 60.0) -> list[CandidatePath]
    # 観測の残りがあればそれを先頭に使い、足りない分をレーン接続で延長する。分岐ごとに1本
```

実装済みの補足（実測）:

- `CandidatePath.truncated` は、分岐数や地図の端で延長を打ち切ったことを示す。
- 別の2シャードで、左折車の約95%、右折車の約91%が正しい向きの接続レーンに割り当てられた。残りは直進レーンか「レーン外」になる。
- 直進車の約1割は、列の中に左右折の接続レーンを含む。**右左折かどうかはレーンの種別だけで決めず、実際の向きの変化も合わせて判断する。**
- 交差点の番号は、大きな交差点や隣り合う交差点で広くまとまることがある。同じ番号だけを根拠に、対向や競合と決めない。

### T3: 競合・行動の公開インターフェース

```python
PathProvider = Callable[[int, int], list[CandidatePath]]   # (agent, t) -> 経路。T2に依存せず差し替え可能

def find_conflicts(scenario, subject: int, paths: PathProvider | None = None,
                   config=ConflictConfig()) -> list[Conflict]  # paths=None なら実現した競合だけ

def slow_intervals(...), decel_intervals(...)               # 低速・停止、減速の区間
def free_flow_arrival(scenario, agent, t_start, path, distance, speed_limit) -> float | None
def yield_evidence(scenario, conflict, ...) -> Literal["strong", "weak", "none"]
def required_decel(speed, distance, arrival_time) -> float
def explained_by_leader(scenario, agent, interval, ...) -> bool  # 同一経路の前車による減速か
```

### T5: イベント・実行基盤

- `events.Event` は仕様書 第7章の項目をすべて持つ。計算できない値は `None`。
- `context.ScenarioContext` は次の節のとおり。他モジュールは呼ばれた時に読み込み、未実装でも単体試験できるようにする。
- `signals.SignalView` は、レーンと時刻から `(SignalState, "recorded" | "imputed" | None)` を返す。記録が `UNKNOWN` か無い場合だけ補正データを使う。
- 補正データは展開すると約29 GBになるので、**ZIPのまま必要な1ファイルだけを読む**。読んだ結果は `$WOMOMINE_DATA/signals/cache/<split>/` に圧縮保存する。

### ScenarioContext

`ScenarioContext` はシーンと、レーン割り当て・競合の計算結果を遅延計算して保持し、検出器どうしで共有する。

## 5. 開発の進め方

- 作業ごとにブランチを切る。`main` への統合は上流の担当者がレビュー後に行う。
- 担当外のモジュールを変えない。必要なら報告に書く。
- 閾値は各モジュール先頭の設定用dataclassにまとめ、単位と根拠を書く。
- 分からないこと、仕様と実データの食い違い、試して失敗したことは、隠さず報告する。
