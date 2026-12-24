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

### 責務の分担

検出器ごとに縦に作ると、旋回の検出や領域の作成を各検出器が別々に持つことになる。そこで、答える問いごとに層を分ける。上の層は下の層だけを使う。

| 層 | モジュール | 答える問い | 決めないこと |
|---|---|---|---|
| 種別 | `detectors.<id>` | 誰と誰がこの種別に当たるか（仕様書4章の追加条件） | 影響があったか、時刻、結果 |
| 組み立て | `encounter` | 候補を証拠判定に渡し、`Event`・`NearMiss` をどう埋めるか | 1つの種別だけに当てはまる条件 |
| 証拠 | `evidence` | その相手のために動きが変わったか（仕様書3.2〜3.5）。遅くなった区間は `speed_phases`、誰もいない場合の動きは `free_motion`、歩行者信号は `crosswalk_signals` に聞き、自分で測り直さない | 種別、相手の選び方、領域の作り方 |
| 優先 | `right_of_way` | 判断した時点の信号の区分は何か（仕様書3.6） | その区分を対象にするか |
| 空間 | `regions` | 2者の通り道はどこで重なるか | 反応したか、どちらが優先か |
| 並び | `lane_order` | その道筋で、すぐ前とすぐ後ろにいるのは誰か | 相手として数えるか |
| 動作 | `maneuvers.turns`、`.lane_changes`、`.merges` | その車両は何をしたか | 相手の有無、影響、理由 |
| 道筋 | `lane_paths` | 途切れない1本の中心線はどれか。隣は別のレーンか、分岐・合流か | 車両が何をしたか |
| 道筋 | `route_extension` | 観測された軌跡を、選ばれたレーンへ段差なくどう続けるか | どのレーンへ進むか |
| 動き | `heading_swings` | 道筋に対して向きがいつ振れ、いつ平行に戻ったか | それが車線変更か |
| 動き | `speed_phases` | いつ減速し、待ち、発進したか | なぜ速度が変わったか |
| 動き | `free_motion` | 誰もいなければどう進んだか | 実際に反応したか |
| 基礎 | `kernels`、`lanes`、`signals`、`crosswalk_signals`、`behavior`、`kinematics`、`geometry`、`context` | 位置、速度、レーン、信号、形 | 上のすべて |

- 型と関数の取り決めは、各モジュールのコードと説明文を正とする。
- WOMDのレーンは短い区間に切れている。横位置や前後関係は、レーン番号や1区間の直線延長ではなく `LanePath` に対して測る。区間の端や中心線の揺れを、車両の横移動と取り違えないためである。
- 動作の層は「何をしたか」だけを答え、理由（障害物の回避、私道への出入りなど）で結果を消さない。理由らしいものは `doubts` に書く。
- 動作の層は、主体にも相手にも同じように使う（A1は対向車の右折を、B3は相手の車線変更を、同じ関数で調べる）。
- 下の層は、情報を黙って捨てない。わずかに条件を満たさなかった動作は `doubts` に理由を付けて返し、進路が決まらない相手は経路を複数返す。使うかどうかは上の層が決める。
- 種別の相手ではないが、主体が動きを変えた本当の理由かもしれないエージェント（A1の判定中の横断歩行者など）は、`Encounter.bystanders` で渡す。
- 必要な判断がどの層にもない場合は、検出器の中に書き足さず、どの層の責務かを添えて報告する。取り決めを直すのは上流の担当者の仕事とする。
- 速度最適化の対象と守ることは [performance.md](performance.md) に従う。
- 依存の向きは `tests/test_layers.py` で確かめる。

検出器の中身は、次の流れを読める形にする。

```python
def detect(ctx):
    for encounter in encounters(ctx):        # 動作 → 相手の候補 → 領域。種別ごとの部分
        assessed = assess(ctx, encounter)    # 共通
        if not assessed.has_evidence:
            continue
        ...                                  # 証拠の後で決まる種別ごとの条件（A1の信号の区分など）
        events.append(build_event(ctx, assessed, signal))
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

### 相手ごとの証拠判定（`evidence/`）

公開名（`assess_opponent`、`summarize`、`EvidenceConfig`、`DEFAULT_CONFIG`、
`EventSummary`、`OpponentAssessment`、`PassageInterval`、`RejectionReason`）は
`womomine.evidence` から使う。中は問いごとに分ける。

| モジュール | 答える問い |
|---|---|
| `types.py` | 型、閾値、棄却理由 |
| `passage.py` | いつ領域に入り、いつ出たか。通過順とPET、中断 |
| `motion.py` | 1台がどう動き、相手以外の何で説明できるか（赤信号、停止標識、発進の途中、前車）。シーン・車両・経路ごとに1回だけ計算して使い回す |
| `timing.py` | 2者がいつ領域を使い、3.2がいつ成り立ち、どの順で通ったか |
| `causes.py` | 相手より急を要する別の相手で説明できる時刻はいつか（`other_opponent_mask`） |
| `rules.py` | 仕様書3.3の証拠1つにつき1つの関数（`slowed_or_stopped`、`braked`、`short_pet`、`aborted`）。主体と相手の停止・減速は同じ関数を引数違いで使う |
| `difficulty.py` | 必要減速度、最小TTC、最大減速度 |
| `assess.py` | `agent_motion`、`pair_timing`、`causes`、`rules` を順に呼び、`OpponentAssessment` にまとめる。判定の規則を持たない |
| `summary.py` | 証拠のある相手だけを残してイベントの値にまとめる |

`assess_opponent` の流れは、主体・相手の `agent_motion` をそれぞれ取得し、領域に対する
`pair_timing` を作り、`causes.other_opponent_mask` を渡して `rules` の各関数を呼び、
`Finding` を `OpponentAssessment` に記録して証拠・棄却・難しさの値を組み立てる。
`rules.Finding.value` は各規則が実際に検査した値（停止・低速の継続時間、減速度、PET）を持ち、
`encounter.evidence_near_misses` は同じ値を再計算せずに使う。

```
assess_opponent(ctx, subject, opponent, region, *,
                subject_route=None, opponent_route=None,
                context_opponents=(), config=EvidenceConfig())
    -> OpponentAssessment
summarize(assessments, *, config=EvidenceConfig()) -> EventSummary
```

種別（A1、A3など）に依存せず、主体・相手・競合領域だけで判定する。
`context_opponents` には `OpponentAssessment`、`Conflict`、相手の添字のほか、
`agent`・`region`・`route` を持つ候補（`encounter.OpponentCandidate` など）も渡せる。
`region` は `Conflict.region` の多角形配列（または `Polygon`）、`subject_route` /
`opponent_route` はシーン座標系の経路点列（`CandidatePath` も可）。経路を渡した
場合は車体幅で広げた経路の重なりを確認し、重ならなければ
`eligibility_rejection = "no_path_overlap"` として競合にしない。経路が
ない場合も観測軌跡の車体矩形（中心点ではない）で領域への進入・退出を測る。

- `OpponentAssessment`
  - `conflict_runs`: 仕様3.2が0.5秒以上続く区間 `(start, end)`（ステップ、両端含む）と `t_start`。
  - `subject_interval` / `opponent_interval`: 車体矩形が領域内にある区間。
    `start_basis` / `end_basis` は `"observed"`（観測・短い欠けの補間）または
    `"inferred"`（経路延長）。`actual` は観測から領域に入ったかどうか。
  - `passed_before_subject` / `pet`: 実際に観測された通過順と、先に出た側の退出から
    後に出た側の進入までの秒数（負は0に丸める）。領域に入っていない相手を
    `True` にしない。
  - `evidence`: 成り立った `events.Evidence` の一覧、`rejected`: 候補ごとの棄却理由
    （`red_signal`, `stop_sign`, `leader`, `other_opponent`, `launching`,
    `opponent_already_cleared`, `outside_conflict`, `no_path_overlap`,
    `opponent_held_by_signal`, `no_conflict`, `inferred_only`）。
  - 主体・相手の低速/停止・減速区間、`t_decision_candidates`、`wait_time`、
    `yield_evidence`、`required_decel`、`min_ttc`、`max_decel`（相手）、
    `subject_max_decel`、`findings`（規則ごとの `Finding`）。
  - `subject_max_decel` / `max_decel` は3.2の成立中と直後の反応猶予の区間だけの値。
    D1の減速度条件は別に保持する証拠として採用された減速の最大値だけを使う。
  - `left_censored` / `right_censored` は仕様書6章のとおり、証拠のある相手との
    競合の始まり・領域からの退出が見えているかで決める。
- 証拠は3.2の成立区間（反応遅れとして `reaction_grace_s=1.0` 秒まで延長）と
  重なるステップだけを数える。相手が領域を出た後の停止・低速は、猶予を超えたら
  その相手の証拠にしない。
- 発進中の低速は、平滑化した速度が1秒先にかけて上がり続けている区間を
  `launching` として待ちに数えない。停止したまま（青なのに発進しない）、
  加速をやめて待つ、相手が抜けてから動く、は待ちとして残る。
- 赤信号（解除後 `signal_release_grace_s` を含む）、一時停止標識の通常の停止
  （`stop_sign_normal_wait_s` まで）、同一経路の前車（`behavior.explained_by_leader`、
  旋回中の前車は主体の経路・車線延長へ投影した前後距離で判定）、別の相手の
  方がより近い/早い到着である減速・停止は、それぞれの理由で棄却する。
  標識で通常より長く待った分、前車がいなくなった後の分は残る。
- 相手（車両）が自分の赤信号で停止し、主体が領域を出るまで動かない場合は競合に
  しない（`opponent_held_by_signal`）。信号は車両・自転車の車線記録だけを使い、
  歩行者には車線信号を当てない。短いPETでも、相手の到着が赤信号・停止標識で
  決まっていた場合や、双方の実際の通過がない場合は `short_pet` を棄却する。
- `summarize` は証拠のある相手だけを `Opponent` に残し、`outcome`、時刻
  （`t_start/t_decision/t_conflict/t_end`）、`min_pet`、`min_ttc`、
  `subject_max_decel`、`required_decel`、`wait_time`、`rejected_gaps`、
  `accepted_gap`、`num_opponents` を仕様どおりまとめる。`to_event_kwargs()` で
  `events.Event` にそのまま渡せる。`accepted_gap` は主体の進入を挟む直前の
  相手の退出から次の相手の進入までの秒数で、次の相手がいなければ `None`。
- 仕様で決めきれなかった点: 相手の低速・停止を証拠にするかは出力項目に
  `opponent_stopped` があるため採用した（歩行者・自転車は速度0.5 m/s未満）。
  反応猶予、標識の通常待ち時間、発進の遅れ許容は初期値であり、第8章の評価で
  調整する。

### T5: イベント・実行基盤

- `events.Event` は仕様書 第7章の項目をすべて持つ。計算できない値は `None`。
- `context.ScenarioContext` は次の節のとおり。他モジュールは呼ばれた時に読み込み、未実装でも単体試験できるようにする。
- `signals.SignalView` は、レーンと時刻から `(SignalState, "recorded" | "imputed" | None)` を返す。記録が `UNKNOWN` か無い場合だけ補正データを使う。
- 補正データは展開すると約29 GBになるので、**ZIPのまま必要な1ファイルだけを読む**。読んだ結果は `$WOMOMINE_DATA/signals/cache/<split>/` に圧縮保存する。

### ScenarioContext

`ScenarioContext` はシーンと、レーン割り当て・競合の計算結果を遅延計算して保持し、検出器どうしで共有する。

## 5. 開発の進め方

- 作業ごとにブランチを切る。`main` への統合は上流の担当者がレビュー後に行う。
- 1つの作業は、1つの層の責務にそろえて発注する。担当外のモジュールを変えない。必要なら報告に書く。
- 閾値は各モジュール先頭の設定用dataclassにまとめ、単位と根拠を書く。
- 分からないこと、仕様と実データの食い違い、試して失敗したことは、隠さず報告する。
