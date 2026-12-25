# womd-mine

Waymo Open Motion Dataset（WOMD）v1.3.1から、**高度な判断を要する運転場面**を探すツールです。左折待ち、合流、車線変更、譲り合いなどを、時刻・相手・結果・確からしさの点数付きで出力します。

判定は規則に基づきます。機械学習モデルもGPUも使いません。

> 非商用の用途に限ります。詳しくは「[ライセンスとデータ](#ライセンスとデータ)」を見てください。

## 検出対象

探すのは、「競合する相手がいて、進む・待つ・譲る・変えるのどれかを選んだ場面」です。右左折や車線変更をしただけでは検出しません。減速、待ち、短い時間差での通過など、相手に応じた証拠が必要です。

- **主体**: 自動運転車（SDC）と、予測対象（`tracks_to_predict`）の車両
- **相手**: シーン内のすべての車両・歩行者・自転車
- **期間**: 1シーンの全体（約9秒、10 Hz）

| ID | 場面 |
|---|---|
| A1 | 対向車がいる左折 |
| A2 | 右折して別の車の流れに入る |
| A3 | 右左折の途中で、横断する歩行者・自転車に対応する |
| A4 | 全員が一時停止する交差点での順番の判断 |
| A5 | 信号のない場所での横断・進入 |
| B1 | 移る先に相手がいる車線変更 |
| B2 | 車線が1本になる所での合流 |
| B3 | 前に割り込まれたときの対応 |
| B4 | 停止車両などを避けるはみ出し（はみ出す先に相手がいる） |
| C1 | 狭い道でのすれ違い |
| C2 | 右左折以外での、歩行者・自転車との譲り合い |
| C3 | 駐車場・私道・路肩からの出入り |

急な減速やニアミスを含むイベントには、`d1_tag` が付きます。正確な条件は[仕様書](docs/event_spec.md)にあります。

## 使い方

### 1. 準備

[uv](https://docs.astral.sh/uv/) を使います。Python 3.13が必要ですが、なければuvが用意します。

```bash
git clone https://github.com/zaochuan5854/womd-mine.git
cd womd-mine
uv sync
cp .env.example .env
```

`.env` に、自分の環境のパスを書きます。

| 変数 | 中身 |
|---|---|
| `WOMDMINE_DATA` | 作業データの置き場所。キャッシュと検出結果をここに書き込む |
| `WOMDMINE_RAW` | WOMDのScenario形式のTFRecordの置き場所（読み取りのみ）。この下に `training/training.tfrecord-00000-of-01000` のように置く |

相対パスは、このリポジトリの直下から数えます。同じ名前の環境変数があれば、そちらを優先します。

### 2. 信号の補正データを置く

この手順は任意ですが、おすすめします。

WOMDの信号の記録は、約7割が欠損か不明です。そのままでは、赤信号で止まった車と、相手に譲って止まった車を区別しにくくなります。

これを補うために、ミシガン大学のチームが、車の動きから信号の色を推定した**補正データ**を公開しています。このツールは、元の記録が欠けている所だけに使います。**なくても動きますが、検出結果は変わります。**

**ダウンロード**: [配布元のリポジトリ](https://github.com/michigan-traffic-lab/WOMD-Traffic-Signal-Data-Improvement)で公開されています。

| 対象 | ファイル | 大きさ |
|---|---|---|
| `training` | [training.zip](https://womdtls.s3.us-east-2.amazonaws.com/training.zip) | 約334 MB |
| `validation` | [validation.zip](https://womdtls.s3.us-east-2.amazonaws.com/validation.zip) | 約30 MB |

**保存先**: `WOMDMINE_DATA` に設定したフォルダの下に `signals` フォルダを作り、**ZIPのまま、名前を変えずに**置きます。展開は不要です（展開すると約29 GBになります）。

```text
<WOMDMINE_DATAのフォルダ>/
└── signals/
    ├── training.zip
    └── validation.zip
```

**有効になる条件**: この場所にZIPがあれば、次に検出したときから自動で使われます。設定は要りません。最初の1回だけ、必要な部分を `signals/cache/` に取り出すので時間がかかります。

**確認方法**: 検出の開始時に、次のような行が出れば有効です。2回目からは `built` が `skipped` に変わります。

```text
signals training shard 00000 built scenes=496
```

補正データを根拠にしたイベントは、`signal_source` が `imputed` になります。

- ZIPを置く前の検出結果には反映されません。もう一度検出してください。
- 無効にするには、`signals` フォルダを別の場所へ移します。ZIPだけを消しても、`signals/cache/` が残っていれば使われます。
- `validation_interactive` では使いません。
- ライセンスは非商用限定です（PolyForm Noncommercial 1.0.0）。

### 3. 元データを変換する

TFRecordを、読み込みの速い形式に変換します。大きさは1シャードで約19 MBです。

```bash
uv run python -m womdmine.io.build_cache --split training --shards 0-4
```

### 4. 検出する

```bash
uv run python -m womdmine.run --split training --shards 0-4 \
  --detectors a1,a2,a3,a4,a5,b1,b2,b3,b4,c1,c2,c3 \
  --name my_run --workers 4
```

結果は `$WOMDMINE_DATA/events/my_run/training/` に、1イベント1行のJSON Linesで保存されます。最初の1回は、計算部分のコンパイルに時間がかかります。

### 5. もっともらしい順に見る

各イベントには、0〜1の点数（`score`）が付きます。

```bash
# 点数の高い50件
uv run python -m womdmine.rank --name my_run --split training --top 50

# 左折と車線変更の0.8以上を、図にして保存する
uv run python -m womdmine.rank --name my_run --split training \
  --type A1,B1 --min-score 0.8 --top 20 --render figures/

# シーン単位で並べ、CSVにも書き出す
uv run python -m womdmine.rank --name my_run --split training --per-scene --csv scenes.csv

# 件数と点数の分布
uv run python -m womdmine.rank --name my_run --split training --summary
```

点数は並べ替えと絞り込みの目安です。**正しい確率ではなく、難しさや危険さも表しません。**

### 主な出力項目

| 項目 | 意味 |
|---|---|
| `scenario_id`, `shard` | どのシーンか |
| `type` | 上の表のID |
| `subject_id`, `opponents` | 主体と相手。相手ごとに証拠と点数を持つ |
| `t_start`, `t_decision`, `t_conflict`, `t_end` | 競合の開始、判断、進入、終了の時刻（0.1秒単位のステップ番号） |
| `signal_source` | 信号の色の根拠。`recorded`（元の記録）、`imputed`（補正データ）、`inferred`（軌跡から推定） |
| `outcome` | `yielded`（譲った）、`went_first`（先に行った）、`aborted`（中断した）、`unresolved`（決まらないまま終わった） |
| `min_pet` | 2者が同じ場所を通った時間差の最小値（秒） |
| `track_jump` | 記録の位置が不自然に跳んでいる。点数は下げてある |

すべての項目は[仕様書の7章](docs/event_spec.md)にあります。

## 処理速度

12種類すべてを検出した場合の実測値です（AMD Ryzen 7 5700X、8コア16スレッド、GPUなし）。変換とコンパイルの時間は含みません。

| 条件 | シーン数 | 時間 | 1秒あたり |
|---|---|---|---|
| 1プロセス | 100 | 平均125 ms/シーン | 約8シーン |
| 4プロセス | 1,938 | 約69秒 | 約28シーン |
| 12プロセス | 241,792 | 約71分 | 約57シーン |

12プロセスの行は、`training` の約半分に当たる496シャードを処理した結果です。122,962シーンから約22.9万件のイベントが見つかりました。

所要時間はシーンによって大きく違い、車両の多い交差点ほど長くかかります。

## 知っておくこと

- **誤検出があります。** 見逃しを減らすことを優先し、迷う例は残しています。人の正解との照合はしていないので、使う前に図で確かめてください。
- 追跡の記録が別の車に飛び移ったシーンや、種別の取り違えが、点数の高いものにも混じることがあります。
- 信号、「譲れ」の標識、ウインカーなど、データに十分に含まれない情報には限界があります。

## 開発

```bash
uv run pytest -q
uv run ruff check src tests
```

実データを使うテストは、データがなければスキップされます。

| 文書 | 内容 |
|---|---|
| [event_spec.md](docs/event_spec.md) | イベントの定義と出力の仕様 |
| [algorithm_design.md](docs/algorithm_design.md) | 判定方法と、その根拠 |
| [architecture.md](docs/architecture.md) | モジュールの分担 |
| [performance.md](docs/performance.md) | 速度の測定と最適化 |
| [detectors/](docs/detectors/) | 種別ごとの説明 |

## ライセンスとデータ

- WOMDのデータは含みません。[Waymo Open Dataset](https://waymo.com/open/) から入手し、その利用規約に従ってください。
- `proto/` の定義ファイルはWaymoのものです。ライセンスは [third_party/waymo_open_dataset/LICENSE](third_party/waymo_open_dataset/LICENSE) にあります。
- 信号の補正データは、Yan et al. (2025) [Improving Traffic Signal Data Quality for the Waymo Open Motion Dataset](https://arxiv.org/abs/2506.07150) のものです。入手方法は「[信号の補正データを置く](#2-信号の補正データを置く)」にあります。PolyForm Noncommercial 1.0.0で公開されており、商用には使えません。
- このリポジトリ自体のライセンスは、まだ決めていません。
