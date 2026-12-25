# 構成とインターフェース

並列に開発するための取り決め。ここにある型・関数名・保存場所を変える場合は、実装者の判断で変えず、理由を付けて報告する。

## 1. 環境

- Python 3.13、`uv` で管理。パッケージ名は `womdmine`、`src/` 配置。
- 主な依存: numpy、scipy、shapely、protobuf、zstandard、matplotlib、pytest、ruff。TensorFlowと `waymo-open-dataset` は使わない。
- テストは `uv run pytest`、静的検査は `uv run ruff check`。どちらも通った状態でコミットする。
- テストはNASやローカルのデータがなくても通ること。実データを使うテストには `@pytest.mark.data` を付け、データがなければスキップする。

## 2. データの場所

| 内容 | 場所 |
|---|---|
| 元データ（読み取り専用） | 環境変数 `WOMDMINE_RAW` の `<split>/<split>.tfrecord-...`。未設定なら `$WOMDMINE_DATA/raw` だけを探す |
| 作業データの根 | 環境変数 `WOMDMINE_DATA`。未設定ならエラー。既定値は持たない |
| 圧縮保存 | `$WOMDMINE_DATA/cache/<split>/<shard番号5桁>.wmc` |
| 信号補正データ | `$WOMDMINE_DATA/signals/<split>/` |
| 検出結果 | `$WOMDMINE_DATA/events/<実行名>/<split>/<shard番号5桁>.jsonl` |
| 評価 | `$WOMDMINE_DATA/eval/<評価名>/` |

- 設定はプロジェクト直下の `.env` に書く（`.env` はGitに入れない）。`.env.example` を写して使う。環境変数を先に読み、空の値は未設定と同じに扱う。相対パスはプロジェクト直下から解釈し、`~` は展開する。設定を読むのは `paths` だけ。
- `data/` はGitに入れない。WOMD由来のデータや画像もコミットしない。
- キャッシュは1シーン平均約30 KB（実測）。全データでも約10 GBの見込みで、すべてローカルに置ける。
- ローカルの空きは約63 GB。`$WOMDMINE_DATA` の合計は40 GB以下とし、常に15 GB以上の空きを残す。
- NASは約8.5 MB/sと遅い。同じシャードを何度も読まず、同時読み込みは2本までにする。

### 分割

| 用途 | シャード |
|---|---|
| 開発・調整 | `training` のみ |
| 最終評価 | `validation`。00060は事前調査で使ったため除く |
| 補助確認 | `validation_interactive` |

調整中に `validation` の事例を見ない、統計を取らない。

## 3. 型（`womdmine/types.py`）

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
| `paths` | `data_root() -> Path`、`raw_root() -> Path \| None` | T1 |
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
| `events` | `Event`、重複整理、JSON Lines入出力（`score` を含む） | T5 |
| `evidence.score` | `score_opponent(...)`、`score_parts(...)`、`ScoreConfig` | T5 |
| `run` | 並列実行のコマンド | T5 |
| `track_quality` | 記録位置の跳び（`track_jumps`） | T5 |
| `rank` | 保存済み run を `score` で並べるコマンド | T5 |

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
| 空間 | `vru_paths` | 歩行者・自転車は与えられた場所（横断歩道や経路の重なり）を横切る（横切ろうとする）か、その場所の候補はどこか（A3・C2共有） | 右左折の選び方、誰を相手にするか、証拠・信号 |
| 並び | `lane_order` | その道筋で、すぐ前とすぐ後ろにいるのは誰か | 相手として数えるか |
| 動作 | `maneuvers.turns`、`.lane_changes`、`.merges`、`.junction_passes` | その車両は何をしたか（交差点では進入レーン・接続レーン・出るレーン・向き・停止線・延長経路・到着/発進/進入/退出時刻・進入路の制御まで） | 相手の有無、影響、理由 |
| 動作 | `maneuvers.road_access` | 1台の車両が道路の外（私道・駐車場・路肩）と走行レーンの間を、いつ・どこで・どちら向き・どの種類で出入りしたか（待ちの推定経路を含む） | 相手、影響、種類ごとの条件 |
| 動作 | `maneuvers.avoidances` | 1台の車両が、どの障害物を、いつ・どちら側へ避けて通り過ぎたか（途中・待ちを含む。設計11.8の1〜7の条件） | 相手、影響、理由 |
| 空間 | `narrow_sections` | その経路のどの区間が2台並んで通れないほど狭く、左右の境界はどこか（列の車は境界にしない） | 誰と会うか、反応 |
| 基礎 | `stationary` | ある時間の範囲でずっと止まっている車両はどれか、信号待ちなどの列の車か（B4・C1共有） | 障害物か、壁か、反応 |
| 基礎 | `agent_facts` | 観測位置・速度・向き・外接矩形 | レーン選択、経路延長、誰を相手にするか |
| 動作 | `detector_support` | 車線変更の疑いをどう扱うか、相手の経路と会う場所はどこか（B1・B3の共通部分）、観測経路を最寄りレーンへ軽く延長した単一路線（B4・C1の共通部分） | 誰を相手に選ぶか、反応したか |
| 動作 | `turn_routes` | 右左折する経路の進入方向、出口レーン、会う場所はどこか（A1・A2の共通部分） | 誰を相手に選ぶか、信号の区分 |
| 動作 | `junction_pairs` | 2台の交差点通過は、別の進入路か、どこで会うか、A4の到着条件に当たるか | 反応したか、どちらが優先か |
| 道筋 | `lane_paths` | 途切れない1本の中心線はどれか。隣は別のレーンか、分岐・合流か。最寄りの方角が合うレーンはどれか（軽い選択） | 車両が何をしたか |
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

### T2/T3間: 交差点通過（`maneuvers.junction_passes`）

```python
@dataclass(frozen=True)
class JunctionPass:
    agent: int; intersection: int | None
    approach_lane: int | None; connector_lanes: tuple[int, ...]; exit_lane: int | None
    direction: TurnType
    approach_heading: float | None; stop_line_xy: np.ndarray | None
    intent_source: IntentSource; route: np.ndarray; observed_length: float
    t_first: int; t_arrive: int | None; t_depart: int | None
    t_enter: int | None; t_exit: int | None
    control: ApproachControl  # signal / stop_sign / none
    has_stop_sign: bool; has_signal: bool; intersection_has_signal: bool
    doubts: tuple[str, ...]; arrived_by_stop: bool
    arrive_bounds: tuple[float, float]  # 到着が観測範囲の外なら、その範囲

def find_junction_passes(ctx, agent, config=None) -> list[JunctionPass]
```

交差点ごとに1台の通過（または進入路での待機）を返す。右左折は `turns.find_turns` の答えを使い、直進は接続レーンの種類と実際の向き変化の両方で確かめる。待ったまま終わる共有レーンはありうる方向をすべて `intent_unknown` 付きで返す。停止標識は進入レーンと接続レーンの両方で探し、信号は進入路のレーン・接続レーンと交差点グループのレーンから記録・補正を読む。`t_arrive` は先行車のいない列の先頭として停止線に着いた時刻で、列の途中で止まっている間は着いたことにしない。交差点の近くを通らない車両はレーン割り当て前に除き、結果は `ScenarioContext.memo` に車両ごとに保持する。境界に曖昧さがある場合は `doubts` に名前を付けて残す。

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
`womdmine.evidence` から使う。中は問いごとに分ける。

| モジュール | 答える問い |
|---|---|
| `types.py` | 型、閾値と根拠、棄却理由、`Finding` / `IntervalDetail` |
| `passage.py` | いつ領域に入り、いつ出たか。実際の通過順、同じ場所のPET、中断。予測は `predicted` と記録する |
| `motion.py` | `speed_phases` の区間だけで1台の動きを作り、相手以外の説明（記録された赤/黄信号で停止線の手前、進入レーンに対応する停止標識、前車、曲がり、歩行者信号/集団発進）を狭く取る。`free_motion` の参照軌道もここで取得し、シーン・車両・経路ごとに `ctx.memo` で使い回す |
| `timing.py` | 2者がいつ領域を使い、3.2がいつ成り立ち、どの順で通ったか。`ArrivalModel` で任意の時刻からの発進時到着余裕 `e(t)` と利用区間を返す。相手の退出は観測を優先し、無ければ予測（`exit_basis` に記録） |
| `rules.py` | 仕様書3.3の証拠ごとの関数（`waited`、`braked`、`short_pet`、`aborted`）。主体と相手は同じ関数を引数違いで使う。待ちは停止・徐行・発進の遅れを `Finding.kind` で区別する |
| `difficulty.py` | 必要減速度、最小TTC、最大減速度（`speed_phases` の加速度） |
| `assess.py` | `agent_motion`、`pair_timing`、相手ごとの前車マスク、`rules` を順に呼び、`OpponentAssessment` にまとめる。判定の規則を持たない |
| `summary.py` | 証拠のある相手だけを残してイベントの値にまとめる |

`evidence/score.py` は相手1者の確からしさ（0〜1）を設計11.9の式で計算する。シーンや軌跡は読まず、`OpponentAssessment`、`EvidenceConfig`、主体の `IntentSource` だけを受け取る。`h` は証拠のしきい値、`L` は PET の上限を `EvidenceConfig` から取り、式固有の定数は `ScoreConfig` にまとめる。`score_parts` は主体・相手の反応、PET、中断、`M`（進路の確かさ）の部分値も返す。検出器は点数を知らず、`encounter` が `track_quality.track_jumps` で記録の跳びを調べ、あれば `ScoreConfig.track_jump_factor` を掛けて `Opponent.score` に入れ、`Event.score` は相手の最大値として導く読み取り専用の値になる。`evidence_near_misses` は、緩めて成立した評価から**緩める前の設定**で点数を付け、`condition_near_miss` の点数は `None` とする。

`assess_opponent` の流れは、主体・相手の `agent_motion` をそれぞれ取得し、領域に対する
`pair_timing` を作り、前車マスクを組んで `rules` の各関数を呼び、`Finding` を
`OpponentAssessment` に記録して証拠・棄却・難しさの値を組み立てる。別の相手を待って
いたことを理由に証拠を落とすことはしない（`other_opponent_mask` は削除）。前車が組の
相手自身のときは、同じ車線の追従だけを前車の説明とし、合流・交差での調整は残す。
`rules.Finding.value` は各規則が実際に検査した値（待ち時間、速度低下、PET）を持ち、
`encounter.evidence_near_misses` は同じ値を使う。各 `Finding.details`（`IntervalDetail`）は
使った区間、`e_before` / `e_after`、退出の根拠、相手以外の説明の有無、種別を持つ。

```
assess_opponent(ctx, subject, opponent, region, *,
                subject_route=None, opponent_route=None,
                config=EvidenceConfig())
    -> OpponentAssessment
summarize(assessments, *, config=EvidenceConfig()) -> EventSummary
```

種別（A1、A3など）に依存せず、主体・相手・競合領域だけで判定する。
`region` は `Conflict.region` の多角形配列（または `Polygon`）、`subject_route` /
`opponent_route` はシーン座標系の経路点列（`CandidatePath` も可）。経路を渡した
場合は車体幅で広げた経路の重なりを確認し、重ならなければ
`eligibility_rejection = "no_path_overlap"` として競合にしない。経路が
ない場合も観測軌跡の車体矩形（中心点ではない）で領域への進入・退出を測る。

- `OpponentAssessment`
  - `conflict_runs`: 仕様3.2が0.5秒以上続く区間 `(start, end)`（ステップ、両端含む）と `t_start`。
  - `subject_interval` / `opponent_interval`: 車体矩形が領域内にある区間。
    `start_basis` / `end_basis` は `"observed"`（観測・短い欠けの補間）または
    `"predicted"`（経路延長）。
  - `passed_before_subject` / `pet`: 実際に観測された通過順と、領域内の同じ場所で
    実際に観測された通過時刻差（同じ場所のサンプル上の最小値）。双方が実際に
    領域を通っていなければ `pet` は `None`。
  - `evidence`: 成り立った `events.Evidence` の一覧。発進の遅れ・徐行での待ちは
    `subject_stopped` / `opponent_stopped` に含め、`findings` の `kind` で区別する。
    `rejected`: 候補ごとの棄却理由（`signal`, `stop_sign`, `leader`, `curve`,
    `launching`, `pedestrian_signal`, `too_small_decel`, `already_after`,
    `still_first`, `not_near`, `wait_too_short`, `wait_after_other_cleared`,
    `opponent_already_cleared`, `outside_conflict`, `no_path_overlap`,
    `opponent_held_by_signal`, `no_conflict`, `inferred_only`, `pet_not_short`）。
  - 主体・相手の低下区間、`t_decision_candidates`、`wait_time`、`yield_evidence`、
    `required_decel`、`min_ttc`、`max_decel`（相手）、`subject_max_decel`、`exit_basis`、
    `findings`（証拠ごとの `Finding`）。
  - `subject_max_decel` / `max_decel` は3.2の成立中と直後の反応猶予の区間だけの値
    （`speed_phases` の加速度）。D1の減速度条件は証拠として採用された減速の最大値だけを使う。
  - 左・右の打ち切りは仕様書6章のとおり、証拠のある相手との競合の始まり・
    領域からの退出が見えているかで決める。
- 動きの証拠は `speed_phases` の区間ごとに見て続く減速をまとめない。減速は
  速度低下が仕様の種別しきい値（車両 1.5 m/s 以上または元の速さの3割以上・0.5 m/s 以上、
  自転車 1.0 m/s 以上かつ25%以上、歩行者は停止または半分以下）を満たし、
  `e(t)` が「ぶつかる・自分が先」以下から「相手の後」へ動いたときだけ採る。
  曲がりのための減速は `free_motion` の速さまでを説明とし、それを下回る分だけを見る。
  待ちは停止・徐行が1秒以上続き、`free_motion` より明らかに遅く（平均・最大とも
  0.5 m/s を超える差）、その時刻に発進したら1秒以上相手と重なる・3秒未満で近づく
  ときに採る。急な発進の途中は待ちに数えず、遅い発進は `launching` と区別する。
- 証拠は3.2の成立区間（反応遅れとして `reaction_grace_s=1.0` 秒まで延長）と
  重なるステップだけを数える。相手が領域を出た後の停止・低速は、猶予を超えたら
  その相手の証拠にしない。
- 赤/黄信号は記録された状態だけを使い、対応する停止線の手前（解除後
  `signal_release_grace_s` を含む）でのみ説明とする。補正（imputed）信号だけでは
  外さない。停止線を越えた後や交差点の中の停止は信号で説明しない。一時停止標識は
  その時点の進入レーンに対応する標識だけを使い、通常の停止
  （`stop_sign_normal_wait_s` まで）とその手前の減速だけを説明とする。前車は
  追従している間だけ説明とし、前車がいなくなった後の分・標識で通常より長く
  待った分は残る。
- 相手（車両・自転車）が自分の記録された赤信号で停止線の手前で止まり、主体が
  領域を出るまで動かない場合は競合にしない（`opponent_held_by_signal`）。信号は
  歩行者に当てない。短いPETでも、双方の実際の通過がない場合は `short_pet` を
  棄却する。信号で説明できるのは、後に領域へ入った側が、先に入った側の実際の
  退出の `short_pet_signal_margin_s`（0.5秒）前以降まで記録赤による停止・減速を
  続けていた場合だけとする。それより早く終わった赤、先に入った側の赤、停止標識は
  棄却理由にしない。
- 歩行者の待ちは `crosswalk_signals.walk_series` が `HELD` の間は
  `pedestrian_signal` とし、信号が不明な場合は同じ横断歩道の他の歩行者や
  横断歩道に沿う車列が `pedestrian_sync_s` 以内に同時に動き出したら信号待ちと
  みなす。歩行者の先の経路・信号は車線信号と混同しない。
- `summarize` は証拠のある相手だけを `Opponent` に残し、`outcome`、時刻
  （`t_start/t_decision/t_conflict/t_end`）、`min_pet`、`min_ttc`、
  `subject_max_decel`、`required_decel`、`wait_time`、`rejected_gaps`、
  `accepted_gap`、`num_opponents` を仕様どおりまとめる。`to_event_kwargs()` で
  `events.Event` にそのまま渡せる。`accepted_gap` は主体の進入を挟む直前の
  相手の退出から次の相手の進入までの秒数で、次の相手がいなければ `None`。
- 仕様で決めきれなかった点: 反応猶予、標識の通常待ち時間、歩行者の同時発進の
  時間差は初期値であり、第8章の評価で調整する。歩行者の自由歩行速度は
  `free_motion` に歩行者用の値がないため `speed_phases` の75%点から決める。

### T5: イベント・実行基盤

- `events.Event` は仕様書 第7章の項目をすべて持つ。計算できない値は `None`。
- `score` は相手・イベント・near-miss の JSON に小数4桁で丸めて出し、`Event.score` は相手の `score` の最大値から導く。`event_id` は `score` と `track_jump` を除いてハッシュするので、点数導入前と同じイベントは同じ ID のまま。`from_dict` は点数付きの行も、`score` のない古い行も読める。重複統合で同じ相手がまとまるときは大きい方の `score` を残す。
- `python -m womdmine.rank --name <run> --split training [--shards ...] [--type A1,C1] [--min-score 0.6] [--max-score ...] [--top 50] [--per-scene] [--summary] [--csv PATH] [--render DIR] [--near-misses]` は、保存済みの run を `score` の降順（同点は `shard, scenario_id, subject_id, type, event_id`）で並べる。`--per-scene` はシーン内のイベント点数の降順タプル（最大値、同点は2番目以降）でシーンを並べ、イベント数も出す。`--render` は `viz.render_case` で順位と点数が分かるファイル名の図を作る。`validation` は `--final-eval` がないと拒否し、`score` のない古い run はエラーにする。`--near-misses` は、イベントの代わりに証拠のしきい値にわずかに届かなかった候補を同じ尺度で並べる。
- `context.ScenarioContext` は次の節のとおり。他モジュールは呼ばれた時に読み込み、未実装でも単体試験できるようにする。
- `signals.SignalView` は、レーンと時刻から `(SignalState, "recorded" | "imputed" | None)` を返す。記録が `UNKNOWN` か無い場合だけ補正データを使う。
- 補正データは展開すると約29 GBになるので、**ZIPのまま必要な1ファイルだけを読む**。読んだ結果は `$WOMDMINE_DATA/signals/cache/<split>/` に圧縮保存する。

### ScenarioContext

`ScenarioContext` はシーンと、レーン割り当て・競合の計算結果を遅延計算して保持し、検出器どうしで共有する。

## 5. 開発の進め方

- 作業ごとにブランチを切る。`main` への統合は上流の担当者がレビュー後に行う。
- 1つの作業は、1つの層の責務にそろえて発注する。担当外のモジュールを変えない。必要なら報告に書く。
- 閾値は各モジュール先頭の設定用dataclassにまとめ、単位と根拠を書く。
- 分からないこと、仕様と実データの食い違い、試して失敗したことは、隠さず報告する。
