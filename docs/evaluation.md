# 盲検評価ツール（`womdmine.evaluate`）

検出器の精度を、判定者に検出器の出力を見せずに測るための道具。評価の判定は**モデルによる判定**であり、人手の正解ではない。報告の冒頭にも必ずそう書く。基準は [eval_criteria.md](eval_criteria.md)、イベント定義は [event_spec.md](event_spec.md) の第3・4章に従う。

## 1. コマンド

すべて `--seed` を必須で取り、同じ入力・同じ種で同じ出力を書く。出力は `$WOMDMINE_DATA/eval/<name>/` 以下（`--root` でデータ根を上書き可）。`validation` は `run` と同じく `--final-eval` がなければ拒否する。確認は `training` 00000〜00480 で行い、`00500/00600/00700/00800` と `validation*` は見ない。

`.env.example` を `.env` に写し、`WOMDMINE_DATA` を設定する。環境変数で渡してもよい。

```bash
export WOMDMINE_DATA=/path/to/womdmine_data

# 1. 層化抽出（run の events / near_misses を入力）
uv run python -m womdmine.evaluate sample \
  --name <評価名> --run <run名> --split training --shards 0 \
  --type A1 --counts det=100,det_ambiguous=20,near=40,rand_likely=60,rand_rest=30 --seed 42

# 2. 判定者用パック（rater_a / rater_b）と答えの対応表（key/）を作る
uv run python -m womdmine.evaluate pack --name <評価名> --seed 42 [--max-opponents 4]

# 3. 判定用紙の形式検査だけ
uv run python -m womdmine.evaluate score --name <評価名> --seed 42 --check-only

# 4. 採点（監査用紙 audit/audit_sheet.jsonl があれば記入済み行を最終判定に使う）
uv run python -m womdmine.evaluate score --name <評価名> --seed 42 \
  [--rater-a PATH] [--rater-b PATH] [--audit PATH] \
  [--audit-fraction 0.15] [--audit-min 10] [--bootstrap 2000]
```

`--counts` は層ごとの希望件数（既定 `det=100, det_ambiguous=20, near=40, rand_likely=60, rand_rest=30`）。`--rater-a/-b` の既定は `pack/rater_a/answer_sheet.jsonl`、`pack/rater_b/answer_sheet.jsonl`。`--check-only` は欠けた行・重複・未知の番号・値の不正・`present=yes` なのに `opponents` が空・表示番号の範囲外・`no` なのに `reject_reason` がない、などを報告し、異常があれば終了コード 1 を返す。`--bootstrap` は再現率区間のための層ごとの事後分布モンテカルロ標本数。

## 2. 出力の置き場所

```
$WOMDMINE_DATA/eval/<name>/
  key/sample.json          # 層・母集団・抽出率・抽出単位（答え側。パックの外）
  key/key.json             # 判定者番号 <-> 元の事例・相手番号 <-> トラックID の対応表
  pack/rater_a/
    001.png, 001.txt, ...  # 図と文章（連番だけ）
    index.html             # オフライン一覧（viz.review_sheet が生成）
    answer_sheet.jsonl     # 記入用の空欄テンプレート（1件1行）
    instructions.md        # 判定者への短い指示
  pack/rater_b/            # 同じ事例の別順序・別番号
  audit/audit_sheet.jsonl  # 監査者が記入する用紙（score が選択して作る）
  audit/instructions.md
  audit/figures/001.png, 001.txt, ...  # 監査対象の図（判定者Aの番号に対応）
  audit/answers.md         # 監査対象の一覧（判定2名の回答と根拠。層・検出器出力は伏せる）
  score.json / score.md    # 採点結果（score.md の冒頭に「モデルによる判定」と暫定表示）
```

監査用の `audit_sheet.jsonl` と `audit/answers.md`、`audit/figures/` には、層名・検出器の相手・検出器の値を入れない。監査者には図・文章・判定者2名の回答と根拠だけを最初に見せる。

## 3. 抽出（`sample`）

単位は「(シーン, 主体, 種別)」。層は次の5つ（旧 `rand` は `rand_likely` / `rand_rest` に分割）。

- `det`: 検出された主体。ただしイベント（同種別の複数イベントを含む）に `signal_control == "ambiguous"` が1つでもあれば `det_ambiguous` に分ける。`det` と `det_ambiguous` は別々に集計する。
- `near`: near-miss にある主体のうち、同種別で検出されていないもの。
- `rand_likely`: 上のどちらでもなく、種別ごとの広い母集団にいて、かつ検出器に依存しない緩い近接条件を満たす主体。
- `rand_rest`: 広い母集団の残り。

広い母集団の条件は `womdmine.evaluate.population` に登録式で置き、検出器のコード・閾値は import しない。新しい種別は `register_population("X1", fn)` で足せる（`fn(scenario, subject_index, lane_graph) -> bool`）。初期登録は緩めの条件:

- **A1**: 左へ45度以上向きを変えた主体、または左折の接続を持つレーンで停止・低速（2 m/s 未満が1秒以上）。
- **A3**: 右左折（45〜150度）した主体、または左右折の接続を持つレーンで停止・低速。
- **B1**: 走行中の主体で、最寄りレーンに左右の隣接レーン（交差点内だけの変化を除く）があり横移動があり得るもの。
- **B2**: 経路（レーン列・将来経路）上に交差点外の合流点がある主体。

`rand_likely` の緩い近接条件も同じく登録式で、`register_likely("X1", fn)`（`fn(scenario, subject_index, lane_graph) -> bool`）で種別ごとに足せる。条件は検出器のコード・閾値を import せず、軌跡と地図だけを使う。初期登録（緩めが目的で、判定自体はしない）:

- **A1**: 対向から来る車両（進入時の向きが概ね90度以上反対）の軌跡が、主体の観測軌跡または左折の候補経路から5 m以内を、時間差6秒以内に通る。
- **A3**: 歩行者・自転車の軌跡が、主体の旋回経路（観測＋左右折の候補経路）の3 m以内を時間差6秒以内に通る、またはその10 m以内から経路へ向かっている（向きの内積0.5以上）。
- **B1**: 主体が隣接レーンへ移った、または交差点外のレーンで中心から1 m以上左右へ寄り、その側（横方向0.5 m以上、距離40 m以内）に車両がいる。
- **B2**: 合流点に別の進入レーンから近づく車両があり、到着時刻の差が6秒以内。

閾値は `population.py` の定数にあり、目的は陽性を集めやすい崖（層）を作ることなので緩めにしている。検出器の閾値とは独立に調整する。

各層の母集団の大きさ・抽出数・抽出率・層内の一意なシーン数・シーン上限を緩めたか・希望に足りず全数を使ったか（`truncated`, `shortfall`）を `key/sample.json` に保存する。同じ層では1シーン1主体までとし、その層のシーン数が希望件数に足りないときだけ上限を緩め、その旨を記録する。

**重みへの影響**: 1シーン1主体の制限により、シーンの主体数が異なる場合の包含確率は単純無作為抽出と厳密には等しくない。再現率では層の母集団の大きさ×標本の陽性率（`N_s p_s`）で近似し、この近似であることと制限を緩めた層を `score.md` に明記する。制限を厳密に補正するには各シーンの層内主体数が必要で、本ツールでは扱っていない。

## 4. パック（`pack`）

- 全層を混ぜて種で並べ替え、各判定者に連番だけの名前（`001`…）を付ける。`rater_a` と `rater_b` は別の順列・別の番号になる（1件のときは同一）。
- 図と文章は `viz.review_sheet`（`frame="fixed"`、`signal_view` と `lane_track` を渡す）で作る。事例のシナリオID・split/shard/index は `blind` に伏せ、エージェントIDも連番に置き換えて図・文章・ファイル名・PNGメタデータに元のIDや層名・検出器の値を残さない。種別は答えの用紙に書く（判定の問いなので許可）。
- 表示する相手は、検出器に依存しない順位（`viz.resolve_opponents` の既定の順位付け。交差・到着時刻差・停止/並走のペナルティ・距離・IDで決まる）を全エージェントについて計算し、検出器の相手（`det`/`det_ambiguous`）または near-miss の相手（`near`）を必ず含めたうえで、同じ上限（既定4）まで中立上位で埋め、同じ中立順位で並べる。検出例だけ相手の数・順序が違う手掛かりは残さない。検出器の相手が上限を超える場合だけは「必ず含める」を優先して上限を超え、`key.json` に `over_limit` を記録する。
- 答えの対応表（`key/key.json`）はパックの外に置く。パック内の全テキスト（`index.html`, `.txt`, `instructions.md`, `answer_sheet.jsonl`）と PNG のテキストチャンクを検査するテストを `tests/test_evaluate.py` に置く。

## 5. 採点（`score`）

- **一致**: `present` の3値（yes/no/unsure）の一致率と Cohen の kappa、unsure を除いた2値の一致率と kappa、相手の表示番号集合の一致率（両者 yes の事例）、`outcome` の一致率（両者非 null の事例）。
- **監査**: 判定が割れた全件、どちらかが unsure の全件、検出例で判定者が yes と答えた相手が検出器の相手と1つも重ならない全件、`outcome` が検出器の値と合わない全件、および一致例（yes/no の一致）から `max(10, ceil(0.15 × 一致例数))` 件の無作為抽出。`audit/audit_sheet.jsonl` を書き、`audit/figures/` に判定者Aの番号で図と文章を写し、`audit/answers.md` に判定2名の回答と根拠を並べる（層・検出器の出力は含めない）。監査者が記入する。記入済み行があれば監査結果を最終判定に使い、全選択行が記入済みなら確定、未記入・一部なら「【暫定】」と明記する。監査がなければ判定者2名の一致を暫定最終判定とし、割れた事例は暫定の `unsure` として扱う。
- **適合率**: `det` と `det_ambiguous` を別々に、Wilson 95%信頼区間付きで出す。`unsure` は (a) 分母から除外、(b) 誤りとして数える、の両方。さらに検出例の適合率を、検出器が記録した属性ごとに分けて、件数が少ない区分にも必ず Wilson 95%区間を添える:
  - 相手の `evidence`: `short_pet` だけの例 / それ以外 / 不明（古い出力で `evidence` が空）。
  - `location`（A3）: `exit_crosswalk` / `entry_crosswalk` / `roadway` など。
  - `signal_control`: `permissive` / `protected` / `ambiguous` など。
  - `outcome`: `yielded` / `went_first` / `aborted` / `unresolved` など。
- **再現率**: 層ごとの陽性率の**点推定は平滑化なし**（`y/n`）で母集団の大きさを重み付けし、検出陽性推定 = `N_det p_det + N_det_ambiguous p_det_ambiguous`、見逃し推定 = `N_near p_near + N_rand_likely p_rand_likely + N_rand_rest p_rand_rest`、再現率 = 検出陽性 /（検出陽性 + 見逃し）。一方、**区間は層ごとに Jeffreys 事前分布の事後分布 `Beta(y+0.5, n−y+0.5)`** を使い、有限母集団係数 `sqrt((N−n)/(N−1))` で点推定の周りに縮小する。全数を調べた層（`n = N`）は不確実性を0にする（点推定と一致し幅0）。再現率の比は層ごとの事後分布から決定論的なモンテカルロ標本で評価し、中央値と95%区間を出す。点推定と事後中央値・区間は両方 `score.json` / `score.md` に出す。層ごとの寄与は、その層の不確実性だけを除いたときの再現率CI上限・下限の変化とCI幅の縮みで示し、陽性0件の層を0で確定させた場合のCI上限・幅の変化もまとめる。さらに、各層の抽出数を10件（母集団が上限）増やし陽性率を同じと仮定したときのCI幅の縮みを表で出す（どの層を増やすと区間が縮むかを見る感度表）。
- **一覧**: 検出例で最終判定が `no` の誤り例、`near`/`rand_likely`/`rand_rest` で最終判定が `yes` の見逃し例、`unsure` の保留例を、`reject_reason`・`evidence`・シーン・主体・相手・検出器の相手付きで出す。検出例で最終判定が `yes` の相手不一致（検出器の相手と重ならない/集合が異なる）と `outcome` 不一致も「判定と検出器の食い違い」として一覧にする。
- **`rand` の限界**: 広い母集団の条件に入らない主体の見逃しは測れないため、結果はその母集団と near-miss に対する推定である（`score.md` に明記）。

## 6. 注意と限界

- 判定はすべてモデルによるもので、人手の正解ではない。監査もモデルまたは別の確認者による判定であり、人手の正解とは区別する。
- 広い母集団の外（A1/A3/B1/B2 の緩い条件に当たらない走行）の見逃しは抽出されないため、再現率はその分を測れない。
- `near` は near-miss に出た主体だけが母集団で、検出器の near-miss 定義に依存する。`rand_likely` / `rand_rest` は検出器に依存しない条件で定義している。`rand_likely` は緩い条件で陽性を集めるための層であり、条件自体は陽性判定ではない。
- 1シーン1主体の上限による重みの近似（上記）、および監査未実施時の暫定性は結果に付記される。
- 再現率区間の Jeffreys 事後分布＋有限母集団補正は近似であり、層ごとの陽性率が小さい・`n` が小さい場合の被覆率は名目95%からずれうる。模擬データで被覆率を確認している（`tests/test_evaluate.py`）。
- `validation` は `--final-eval` があるときだけ処理する。`training` の 00500/00600/00700/00800 は通常の確認に使わない。
- 再現率は2つの値で報告する。**合否の目安には `rand_rest` を除いた値**（near と rand_likely に対する値）を使い、全層の値を参考として並べる。`rand_rest` は数千主体から数十件しか抜かないため、陽性0件でも全層の区間は大きく広がる。`rand_rest` に陽性が出た場合は、近接条件が狭すぎるとみなして条件を見直す。
