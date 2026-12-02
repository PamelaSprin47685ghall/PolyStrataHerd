# PolyStrataHerd · wip 交接

## K-027 engineering gates

91/91 selected gates passed: verifier 18/18, serial CTest 58/58 (0 skipped, 0 failed), Python 8/8 + 4/4, and 3/3 fail-closed/toggle checks. The CTest filter was `^herd\.(turbo3_codec|turbo4_codec|saw4_codec|bfla_prefill|hachi_attention|vmm_kv_plane|turbo3_attention|turbo3_overhaul|leapquant_.*|hachiware_.*|module_loader|seams|registry|orphan_seam)$`; upstream and unbuilt diagnostic tests are excluded, not 248/248. `HERD_MODULES=none` and unset `HERD_TQ_KV` reported zero seams with help exit 2; invalid `HERD_TQ_KV` aborted with exit 134. Upstream porcelain was empty; pre-existing untracked `.kanban/` was not touched. Logs: `/tmp/polystrata_xiyouji_sota_final/{ctest-canonical.log,gates.log,toggles.log,final-integrity.log}`.

## K-027 Wave 3 — final binary quality ledger

Canonical engine MD5 `74ac6b9bb88e823c921af35223af68d7`, SHA-256 `786ef391faabc9d59a21740dc5ec3086c830a5afc3aff170d4e87ace46c2a35b`; logits MD5 `296accc06e8cce01c1d1a5cd5ce69209`, SHA-256 `036c9800dac1ec91598fc1713a6bcb89cbf56062ec0a5f2b9635725151fb2305`. The logits SHA-256 matches K-026 Wave 1 exactly, so its retained 17-sample dual-corpus ledger is valid for this binary. Mean KL ≤0.01, max KL ≤0.1, top-1 ≥0.95; nine of ten comparisons fail, and legacy Leap only passes.

| corpus | arm | mean KL | max KL | top-1 | quality |
|---|---|---:|---:|---:|---|
|西游记|saw4_only|0.0364336962|0.155861047|14/17|FAIL|
|西游记|bfla_saw4|0.061555235|0.473755847|14/17|FAIL|
|西游记|hachi_saw4|0.0449120899|0.120781761|15/17|FAIL|
|西游记|leap_only|0.0255489605|0.126597517|15/17|FAIL|
|西游记|all4|0.0496067646|0.111256824|14/17|FAIL|
|legacy|saw4_only|0.0472087657|0.415014393|15/17|FAIL|
|legacy|bfla_saw4|0.320460558|1.43586334|14/17|FAIL|
|legacy|hachi_saw4|0.0911640336|0.650465|14/17|FAIL|
|legacy|leap_only|0.00978339714|0.0461487932|17/17|PASS|
|legacy|all4|0.203613991|0.985570232|14/17|FAIL|

K-026 ablations identified contributions from both K and V; disabling Hachi sealing matched SAW4, while BFLA sparse support contributed substantial legacy error. Signed-linear refinement and Lloyd–Max did not pass the thresholds. Details and matched controls: `/tmp/k026.9IhDzF/README.md`.

### Live RX 6800 showdown

Max-context 32768 / 131072 / 262144 for 16K / 64K / 128K, batch 0, q8_0, VRAM reserve 512 MiB, expert reserve 0; Pure lookup 0/no-draft, Draft lookup 3. GEN128 inclusive. K-022 used GEN64 at 64K, so decode comparisons across those runs differ in duration.

|mode|nominal|arm|prompt|generated|prefill s|TTFT s|decode tok/s|peak MiB|accept/offered|net VMM MiB|
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
|pure|16384|none|16353|128|11.6833|11.7005|62.3447|15557.652|0/0|0.000|
|pure|16384|none_rtrim|16353|128|11.5646|11.5805|62.5886|15557.656|0/0|0.000|
|pure|16384|saw4_only|16353|128|11.2683|11.2843|71.5284|15382.988|0/0|0.000|
|pure|16384|bfla_saw4|16353|128|8.8568|8.8736|71.2695|15387.230|0/0|0.000|
|pure|16384|hachi_saw4|16353|128|11.2140|11.2304|64.5877|15355.680|0/0|18.831|
|pure|16384|leap_only|16353|128|11.2098|11.2261|63.6689|15467.758|0/0|0.000|
|pure|16384|all4|16353|128|8.5742|8.5909|66.1396|15276.031|0/0|18.837|
|pure|65536|none|65527|128|97.1498|97.2073|40.7565|15842.395|0/0|0.000|
|pure|65536|none_rtrim|65527|128|97.6991|97.7552|39.6297|15842.379|0/0|0.000|
|pure|65536|saw4_only|65527|128|93.8503|93.9072|66.3350|15569.043|0/0|0.000|
|pure|65536|bfla_saw4|65527|128|52.7367|52.7977|66.0782|15589.316|0/0|0.000|
|pure|65536|hachi_saw4|65527|128|94.0769|94.1331|66.5696|15628.754|0/0|40.697|
|pure|65536|leap_only|65527|128|96.1436|96.2011|42.3925|15850.352|0/0|0.000|
|pure|65536|all4|65527|128|51.8595|51.9161|67.7141|15557.105|0/0|40.697|
|pure|131072|none_rtrim|131072|128|330.4805|330.5902|26.8040|15883.496|0/0|0.000|
|pure|131072|all4|131072|128|144.9269|145.0355|62.9333|15925.113|0/0|163.186|
|draft|16384|none|16353|128|11.6058|11.6251|60.8857|15557.660|2/12|0.000|
|draft|16384|none_rtrim|16353|128|11.5401|11.5605|60.3973|15557.656|2/12|0.000|
|draft|16384|saw4_only|16353|128|11.2667|11.2846|69.0809|15382.980|2/12|0.000|
|draft|16384|bfla_saw4|16353|128|8.8328|8.8585|69.7282|15387.234|3/11|0.000|
|draft|16384|hachi_saw4|16353|128|11.2077|11.2299|63.0666|15363.672|2/11|18.834|
|draft|16384|leap_only|16353|128|11.2027|11.2213|63.4166|15467.770|4/9|0.000|
|draft|16384|all4|16353|128|8.5949|8.6194|64.2087|15268.047|2/11|18.836|
|draft|65536|none|65527|128|97.0405|97.1139|35.9389|15842.625|2/13|0.000|
|draft|65536|none_rtrim|65527|128|97.6679|97.7390|36.4029|15842.617|2/13|0.000|
|draft|65536|saw4_only|65527|128|93.9547|94.0241|65.7726|15569.055|14/28|0.000|
|draft|65536|bfla_saw4|65527|128|52.7112|52.7801|63.3946|15589.324|12/35|0.000|
|draft|65536|hachi_saw4|65527|128|93.9711|94.0416|63.7101|15632.738|4/17|40.697|
|draft|65536|leap_only|65527|128|96.2250|96.2941|41.8219|15850.355|6/18|0.000|
|draft|65536|all4|65527|128|51.9059|51.9751|64.2667|15563.121|3/17|40.697|


### Live telemetry


EB totals cover reported seals; BFLA group keys are sampled trace records, not all plans; drift totals cover reported slices.

|run|EB kept/eligible per seal|BFLA group keys kept/eligible|BFLA drift rows/rows|
|---|---|---|---|
|pure-16384-bfla_saw4|—|47777/121185 (16 records)|105/140490 (140 records)|
|pure-16384-hachi_saw4|80883/161920 (10 records)|—|—|
|pure-16384-all4|80857/161920 (10 records)|47777/121185 (16 records)|110/140490 (140 records)|
|pure-65536-bfla_saw4|—|569792/1687296 (54 records)|687/632230 (620 records)|
|pure-65536-hachi_saw4|326680/653350 (10 records)|—|—|
|pure-65536-all4|326680/653350 (10 records)|569792/1687296 (54 records)|616/632230 (620 records)|
|pure-131072-all4|654399/1308800 (10 records)|2101248/6694528 (105 records)|1060/1287680 (1260 records)|
|draft-16384-bfla_saw4|—|47777/121185 (16 records)|105/140490 (140 records)|
|draft-16384-hachi_saw4|80871/161920 (10 records)|—|—|
|draft-16384-all4|80863/161920 (10 records)|47777/121185 (16 records)|110/140490 (140 records)|
|draft-65536-bfla_saw4|—|569792/1687296 (54 records)|687/632230 (620 records)|
|draft-65536-hachi_saw4|326680/653350 (10 records)|—|—|
|draft-65536-all4|326680/653350 (10 records)|569792/1687296 (54 records)|616/632230 (620 records)|


### Genuine 128K Pure scaling

The 131,072-token prompt is a contiguous original 《西游记》 prefix (no padding or repetition), token 8-gram uniqueness 0.997314310. With max-context 262144, GEN128, lookup 0/no-draft, `none_rtrim` vs `all4` prefill was 330.4805 vs 144.9269 s, TTFT 330.5902 vs 145.0355 s, and inclusive decode 26.8040 vs 62.9333 tok/s; peak VRAM 15883.496 vs 15925.113 MiB. All4 net VMM savings were 163.186 MiB. Its live seals retained 654399/1308800 EB rows over 10 layers; traced BFLA groups kept 2101248/6694528 keys, with 1060/1287680 drift rows (1260 slices). Full raw evidence: `/tmp/polystrata_xiyouji_sota_final/`.

## Historical K-022 integration (not the current binary)

### K-022: BFLA prefill and HachiWare decode

- BFLA no longer treats a large token-to-token change in the post-RoPE query as a reason to fall back. Each row instead compares its strongest selected and omitted block prototypes. A strong omitted score can still force that row to use dense causal attention. This is a retrieval heuristic, not a bound on omitted probability mass.
- When HachiWare declines a seal because the VRAM budget is negative, it keeps using dense decode and does not retry or block graph replay until another complete backing allocation can be released. The boundary uses each KV plane's actual allocation and row sizes. A successful seal at that boundary still counts toward end-to-end decode time.

### Pure results at a glance

- **BFLA prefill met both length targets.** At 64K, `bfla_saw4` and `all4` took 57.6631 s and 57.7490 s versus 96.6249 s for `none`. At 16K they took 9.3197 s and 9.2284 s versus 11.3560 s. The largest drift rate across both lengths and modes was 0.0601%.
- **The universal speed sweep did not pass.** Each module arm beat `none` on Pure decode at both lengths, and `all4` led Pure decode at 64K. It did not lead Pure decode at 16K or prefill at 64K. `leap_only` also trailed `none` on 64K Pure prefill.

### 16K decode: declined attempts vs. successful seal

Removing the retry loop reduced 310 decline messages to 10 for each of the two Hachi arms. It did not remove the seal itself: the 16K Pure boundary interval at row 16,384 took 204.424 ms for `hachi_saw4` and 215.441 ms for `all4`, versus 13.950 ms for `saw4_only`. Both Hachi arms beat `none` in full decode, but neither beats `saw4_only`. Full decode rates include the boundary interval.

## K-022 — RX 6800 《西游记》评书 live results

16K = 16,353 prompt tokens, GEN128; 64K = 65,527 prompt tokens, GEN64. Greedy, `--batch 0`, `--lookup 0 --no-draft` for Pure, `--lookup 3` for Draft. `none_rtrim` is the matched resident-trim control. Decode includes all generated tokens, including any seal at the complete-BO frontier. Raw logs, timestamps, output IDs, and decoded text: `/tmp/polystrata_xiyouji_final/`.

```text
6dfe3933b57521c9e324d8301959b225  build/wip-sage/upstream/strata-poly
49f4363f72de3f8b18d6160a666454d1  build/wip-sage/features/turboquant-kv/herd-sage-logits
```

### pure 16384 (GEN 128) — K-022 binary `6dfe3933b57521c9e324d8301959b225`

|arm|prompt|gen/limit|finish|prefill s|decode ms|decode tok/s|ms/tok|vs none|vs none_rtrim|accepted/offered|acceptance|READY MiB|peak MiB|punched MiB|net MiB|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|none|16353|128/128|length|11.3560|2047.5|62.51526252|15.99609375|1.000000|0.998730|0/0|N/A|15536.223|15557.668|0.000|0.000|
|none_rtrim|16353|128/128|length|11.3590|2044.9|62.59474791|15.97578125|1.001271|1.000000|0/0|N/A|15536.211|15557.660|0.000|0.000|
|saw4_only|16353|128/128|length|11.2101|1817.0|70.44578976|14.19531250|1.126857|1.125427|0/0|N/A|15361.469|15382.961|0.000|0.000|
|bfla_saw4|16353|128/128|length|9.3197|1811.6|70.65577390|14.15312500|1.130216|1.128781|0/0|N/A|15361.461|15387.211|0.000|0.000|
|hachi_saw4|16353|128/128|length|11.1972|2005.2|63.83403152|15.66562500|1.021095|1.019799|0/0|N/A|15201.152|15355.617|80.000|18.811|
|leap_only|16353|128/128|length|11.3332|2014.8|63.52987890|15.74062500|1.016230|1.014939|0/0|N/A|15440.168|15467.746|0.000|0.000|
|all4|16353|128/128|length|9.2284|1994.0|64.19257773|15.57812500|1.026830|1.025527|0/0|N/A|15105.105|15269.957|80.000|18.811|

|arm|prefill s base→new (Δ, ×)|decode tok/s base→new (×)|READY MiB base→new|peak MiB base→new|net MiB base→new|acceptance base→new|
|:--|:--|:--|:--|:--|:--|:--|
|none|11.3528 → 11.3560 (+0.0032 s, 1.0003×)|62.342 → 62.515 (1.0028×)|15536.211 → 15536.223|15557.656 → 15557.668|0.000 → 0.000|—|
|none_rtrim|11.3575 → 11.3590 (+0.0015 s, 1.0001×)|62.479 → 62.595 (1.0019×)|15536.215 → 15536.211|15557.660 → 15557.660|0.000 → 0.000|—|
|saw4_only|11.1860 → 11.2101 (+0.0241 s, 1.0022×)|70.578 → 70.446 (0.9981×)|15361.484 → 15361.469|15382.977 → 15382.961|0.000 → 0.000|—|
|bfla_saw4|12.0681 → 9.3197 (-2.7484 s, 0.7723×)|70.446 → 70.656 (1.0030×)|15361.457 → 15361.461|15387.195 → 15387.211|0.000 → 0.000|—|
|hachi_saw4|11.1915 → 11.1972 (+0.0057 s, 1.0005×)|64.215 → 63.834 (0.9941×)|15201.152 → 15201.152|15357.609 → 15355.617|18.811 → 18.811|—|
|leap_only|11.2984 → 11.3332 (+0.0348 s, 1.0031×)|63.644 → 63.530 (0.9982×)|15440.172 → 15440.168|15467.750 → 15467.746|0.000 → 0.000|—|
|all4|12.0177 → 9.2284 (-2.7893 s, 0.7679×)|65.316 → 64.193 (0.9828×)|15105.109 → 15105.105|15271.957 → 15269.957|18.811 → 18.811|—|

Exact matching prefix tokens vs same-mode `none`: {"none": 128, "none_rtrim": 128, "saw4_only": 8, "bfla_saw4": 2, "hachi_saw4": 8, "leap_only": 8, "all4": 2}

行者道：“师父，前面就是火焰山。过了此山，就是牛魔王的界下。这山乃我老孙当年大闹天宫时，一脚踢翻了太上老君的八卦炉，落下几

行者道：“师父，前面就是火焰山。过了此山，就是牛魔王的界下。这山乃我老孙当年大闹天宫时，一脚踢翻了太上老君的八卦炉，落下几

三藏勒住丝缰，用手搭凉篷，往前方一指道：“徒弟们，你看前面那山，云雾蒸腾，红光隐隐，莫不是火焰山到了？”

行者闻言，跳上云端，定睛观看，果然见那山脚下红云滚滚，热气蒸人。他按落云头，对师父道：“师父，正是火焰山。这山乃是当年

这一去，不觉过了几时。正是那三伏炎蒸，三秋肃杀交替的时节。那天气真个是：赤日炎炎似火烧，野田禾稻半枯焦。行人肚里空焦燥，行者牵马过荒郊。

这一日，师徒们正行处，只觉那热气烘烘，蒸人

却说那唐僧在马上，只觉汗流浃背，把缰绳勒得紧紧的，回头叫道：“徒弟们，这天气如何？怎的这般炎热？”

行者道：“师父，前面就是火焰山了。这地方热得紧，就是铁打的汉子，也受不住这火气。”

八戒听了，把钉耙往肩上一扛，嘟囔道：“师父

三藏勒住丝缰，下得马来，用手搭凉篷，往四下里张望。但见那：
赤日炎炎似火烧，野田禾稻半枯焦。
行人肚内空焦燥，村舍炊烟断复遥。

三藏道：“徒弟们，前面那山，好生火热，不知是何方境界？”行者道：“师父

这一日，行经一处，只觉那热气烘烘，如坐蒸笼。三藏勒住丝缰，下马歇息，抬头看时，但见那山势嵯峨，红光灼灼，正是那八百里火焰山。三藏心中暗叫苦：“这火界如何过得？若烧焦了

### pure 65536 (GEN 64) — K-022 binary `6dfe3933b57521c9e324d8301959b225`

|arm|prompt|gen/limit|finish|prefill s|decode ms|decode tok/s|ms/tok|vs none|vs none_rtrim|accepted/offered|acceptance|READY MiB|peak MiB|punched MiB|net MiB|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|none|65527|64/64|length|96.6249|1645.9|38.88450088|25.71718750|1.000000|0.942949|0/0|N/A|15238.711|15842.387|0.000|0.000|
|none_rtrim|65527|64/64|length|97.4047|1552.0|41.23711340|24.25000000|1.060503|1.000000|0/0|N/A|15238.715|15842.406|0.000|0.000|
|saw4_only|65527|64/64|length|94.1176|1008.8|63.44171293|15.76250000|1.631542|1.538462|0/0|N/A|15216.922|15569.035|0.000|0.000|
|bfla_saw4|65527|64/64|length|57.6631|1009.2|63.41656758|15.76875000|1.630896|1.537852|0/0|N/A|15216.914|15589.285|0.000|0.000|
|hachi_saw4|65527|64/64|length|94.3882|986.4|64.88240065|15.41250000|1.668593|1.573398|0/0|N/A|15216.211|15628.684|280.000|40.697|
|leap_only|65527|64/64|length|96.9158|1510.3|42.37568695|23.59843750|1.089783|1.027610|0/0|N/A|15142.672|15850.332|0.000|0.000|
|all4|65527|64/64|length|57.7490|969.9|65.98618414|15.15468750|1.696979|1.600165|0/0|N/A|15120.176|15549.031|280.000|40.697|

|arm|prefill s base→new (Δ, ×)|decode tok/s base→new (×)|READY MiB base→new|peak MiB base→new|net MiB base→new|acceptance base→new|
|:--|:--|:--|:--|:--|:--|:--|
|none|96.6272 → 96.6249 (-0.0023 s, 1.0000×)|38.402 → 38.885 (1.0126×)|15238.715 → 15238.711|15842.355 → 15842.387|0.000 → 0.000|—|
|none_rtrim|97.3711 → 97.4047 (+0.0336 s, 1.0003×)|40.861 → 41.237 (1.0092×)|15238.715 → 15238.715|15842.367 → 15842.406|0.000 → 0.000|—|
|saw4_only|94.0187 → 94.1176 (+0.0989 s, 1.0011×)|63.770 → 63.442 (0.9948×)|15216.910 → 15216.922|15569.027 → 15569.035|0.000 → 0.000|—|
|bfla_saw4|106.0780 → 57.6631 (-48.4149 s, 0.5436×)|63.637 → 63.417 (0.9965×)|15216.922 → 15216.914|15589.285 → 15589.285|0.000 → 0.000|—|
|hachi_saw4|94.6242 → 94.3882 (-0.2360 s, 0.9975×)|64.594 → 64.882 (1.0045×)|15216.215 → 15216.211|15624.688 → 15628.684|40.697 → 40.697|—|
|leap_only|97.0094 → 96.9158 (-0.0936 s, 0.9990×)|42.072 → 42.376 (1.0072×)|15142.672 → 15142.672|15850.340 → 15850.332|0.000 → 0.000|—|
|all4|106.2162 → 57.7490 (-48.4672 s, 0.5437×)|65.891 → 65.986 (1.0014×)|15120.160 → 15120.176|15565.000 → 15549.031|40.697 → 40.697|—|

Exact matching prefix tokens vs same-mode `none`: {"none": 64, "none_rtrim": 64, "saw4_only": 8, "bfla_saw4": 2, "hachi_saw4": 28, "leap_only": 28, "all4": 28}

三藏勒住丝

三藏勒住丝

光阴似箭，日月如梭。这一日，

三藏勒住丝

### draft 16384 (GEN 128) — K-022 binary `6dfe3933b57521c9e324d8301959b225`

|arm|prompt|gen/limit|finish|prefill s|decode ms|decode tok/s|ms/tok|vs none|vs none_rtrim|accepted/offered|acceptance|READY MiB|peak MiB|punched MiB|net MiB|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|none|16353|128/128|length|11.6386|2111.2|60.62902615|16.49375000|1.000000|0.995074|2/12|16.67%|15536.211|15557.652|0.000|0.000|
|none_rtrim|16353|128/128|length|11.5535|2100.8|60.92916984|16.41250000|1.004950|1.000000|2/12|16.67%|15536.219|15557.664|0.000|0.000|
|saw4_only|16353|128/128|length|11.3235|1850.4|69.17423260|14.45625000|1.140942|1.135322|4/11|36.36%|15361.477|15382.969|0.000|0.000|
|bfla_saw4|16353|128/128|length|9.4552|1869.3|68.47483015|14.60390625|1.129407|1.123843|4/12|33.33%|15361.461|15387.211|0.000|0.000|
|hachi_saw4|16353|128/128|length|11.2693|2105.6|60.79027356|16.45000000|1.002660|0.997720|1/7|14.29%|15201.145|15359.605|80.000|18.811|
|leap_only|16353|128/128|length|11.4014|2090.9|61.21765747|16.33515625|1.009709|1.004735|4/20|20.00%|15440.168|15467.758|0.000|0.000|
|all4|16353|128/128|length|9.2834|2006.9|63.77995914|15.67890625|1.051971|1.046789|4/17|23.53%|15105.098|15275.949|80.000|18.811|

|arm|prefill s base→new (Δ, ×)|decode tok/s base→new (×)|READY MiB base→new|peak MiB base→new|net MiB base→new|acceptance base→new|
|:--|:--|:--|:--|:--|:--|:--|
|none|11.6625 → 11.6386 (-0.0239 s, 0.9980×)|60.575 → 60.629 (1.0009×)|15536.211 → 15536.211|15557.656 → 15557.652|0.000 → 0.000|16.67% → 16.67%|
|none_rtrim|11.5641 → 11.5535 (-0.0106 s, 0.9991×)|60.828 → 60.929 (1.0017×)|15536.211 → 15536.219|15557.660 → 15557.664|0.000 → 0.000|16.67% → 16.67%|
|saw4_only|11.3163 → 11.3235 (+0.0072 s, 1.0006×)|69.238 → 69.174 (0.9991×)|15361.480 → 15361.477|15382.973 → 15382.969|0.000 → 0.000|36.36% → 36.36%|
|bfla_saw4|12.1897 → 9.4552 (-2.7345 s, 0.7757×)|69.823 → 68.475 (0.9807×)|15361.461 → 15361.461|15387.207 → 15387.211|0.000 → 0.000|43.75% → 33.33%|
|hachi_saw4|11.2431 → 11.2693 (+0.0262 s, 1.0023×)|62.130 → 60.790 (0.9784×)|15201.148 → 15201.145|15361.605 → 15359.605|18.811 → 18.811|14.29% → 14.29%|
|leap_only|11.4516 → 11.4014 (-0.0502 s, 0.9956×)|60.460 → 61.218 (1.0125×)|15440.168 → 15440.168|15467.754 → 15467.758|0.000 → 0.000|20.00% → 20.00%|
|all4|12.0909 → 9.2834 (-2.8075 s, 0.7678×)|64.042 → 63.780 (0.9959×)|15105.105 → 15105.098|15275.949 → 15275.949|18.811 → 18.811|7.14% → 23.53%|

Exact matching prefix tokens vs same-arm pure decoding: {"none": 128, "none_rtrim": 128, "saw4_only": 8, "bfla_saw4": 8, "hachi_saw4": 8, "leap_only": 53, "all4": 29}

Exact matching prefix tokens vs same-mode `none`: {"none": 128, "none_rtrim": 128, "saw4_only": 28, "bfla_saw4": 2, "hachi_saw4": 28, "leap_only": 8, "all4": 2}

行者道：“师父，前面就是火焰山。过了此山，就是牛魔王的界下。这山乃我老孙当年大闹天宫时，一脚踢翻了太上老君的八卦炉，落下几

行者道：“师父，前面就是火焰山。过了此山，就是牛魔王的界下。这山乃我老孙当年大闹天宫时，一脚踢翻了太上老君的八卦炉，落下几

三藏下马，用手拭汗，叫道：“悟空，前面这山好生古怪，热得紧！”

行者道：“师父，此山名唤火焰山，是当年

正是那：
赤日炎炎似火烧，野田禾稻半枯焦。
行人肚里空焦燥，行者心下也煎熬。

这一日，师徒们行到那火焰山界。但见那：
赤红云气遮天半，紫焰烟霞罩地生。
烘烘火气侵肌骨

云蒸霞蔚，日色昏黄。远观那山，好似火盆；近看那岭，犹如炭窑。热浪

三藏勒住丝缰，下马四下里张望，但见那前面山势嵯峨，红云滚滚，热气蒸人。三藏道：“徒弟们，前面这山好生炎热，不知是何方境界？”

行者道：“师父，这里正是火焰山。过了此山，就是西梁女国了。”

三藏闻言，眉头紧锁，

行者道：“师父，这山名叫火焰山，是当年老孙大闹天宫时，推倒太上老君

### draft 65536 (GEN 64) — K-022 binary `6dfe3933b57521c9e324d8301959b225`

|arm|prompt|gen/limit|finish|prefill s|decode ms|decode tok/s|ms/tok|vs none|vs none_rtrim|accepted/offered|acceptance|READY MiB|peak MiB|punched MiB|net MiB|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|none|65527|64/64|length|97.3149|1869.0|34.24291065|29.20312500|1.000000|1.056340|2/10|20.00%|15238.715|15842.621|0.000|0.000|
|none_rtrim|65527|64/64|length|97.9321|1974.3|32.41655270|30.84843750|0.946665|1.000000|2/10|20.00%|15238.719|15842.625|0.000|0.000|
|saw4_only|65527|64/64|length|94.2827|1091.9|58.61342614|17.06093750|1.711695|1.808133|3/10|30.00%|15216.910|15569.027|0.000|0.000|
|bfla_saw4|65527|64/64|length|57.8112|1044.2|61.29094043|16.31562500|1.789887|1.890730|7/17|41.18%|15216.918|15589.285|0.000|0.000|
|hachi_saw4|65527|64/64|length|94.5809|1097.8|58.29841501|17.15312500|1.702496|1.798415|2/9|22.22%|15216.219|15626.684|280.000|40.697|
|leap_only|65527|64/64|length|97.1259|1594.5|40.13797429|24.91406250|1.172154|1.238194|2/9|22.22%|15142.680|15850.340|0.000|0.000|
|all4|65527|64/64|length|57.7636|1053.0|60.77872745|16.45312500|1.774929|1.874929|2/10|20.00%|15120.172|15565.020|280.000|40.697|

|arm|prefill s base→new (Δ, ×)|decode tok/s base→new (×)|READY MiB base→new|peak MiB base→new|net MiB base→new|acceptance base→new|
|:--|:--|:--|:--|:--|:--|:--|
|none|97.2793 → 97.3149 (+0.0356 s, 1.0004×)|33.954 → 34.243 (1.0085×)|15238.715 → 15238.715|15842.625 → 15842.621|0.000 → 0.000|20.00% → 20.00%|
|none_rtrim|97.9380 → 97.9321 (-0.0059 s, 0.9999×)|36.767 → 32.417 (0.8817×)|15238.715 → 15238.719|15842.504 → 15842.625|0.000 → 0.000|22.22% → 20.00%|
|saw4_only|94.3092 → 94.2827 (-0.0265 s, 0.9997×)|58.689 → 58.613 (0.9987×)|15216.922 → 15216.910|15569.039 → 15569.027|0.000 → 0.000|30.00% → 30.00%|
|bfla_saw4|106.2989 → 57.8112 (-48.4877 s, 0.5439×)|57.538 → 61.291 (1.0652×)|15216.918 → 15216.918|15589.285 → 15589.285|0.000 → 0.000|18.18% → 41.18%|
|hachi_saw4|94.5838 → 94.5809 (-0.0029 s, 1.0000×)|60.275 → 58.298 (0.9672×)|15216.215 → 15216.219|15630.672 → 15626.684|40.697 → 40.697|22.22% → 22.22%|
|leap_only|97.0038 → 97.1259 (+0.1221 s, 1.0013×)|40.292 → 40.138 (0.9962×)|15142.672 → 15142.680|15850.340 → 15850.340|0.000 → 0.000|22.22% → 22.22%|
|all4|106.2757 → 57.7636 (-48.5121 s, 0.5435×)|62.457 → 60.779 (0.9731×)|15120.160 → 15120.172|15559.012 → 15565.020|40.697 → 40.697|30.77% → 20.00%|

Exact matching prefix tokens vs same-arm pure decoding: {"none": 64, "none_rtrim": 64, "saw4_only": 12, "bfla_saw4": 12, "hachi_saw4": 35, "leap_only": 60, "all4": 30}

Exact matching prefix tokens vs same-mode `none`: {"none": 64, "none_rtrim": 64, "saw4_only": 8, "bfla_saw4": 2, "hachi_saw4": 28, "leap_only": 28, "all4": 28}

三藏勒住丝

三藏勒住丝

三藏勒

三藏勒

三藏勒住丝

### Drift and seal counters (all traced slices)

| Mode | Prompt | Arm | Dense escapes / sparse candidates | Declined seals | Successful seals |
|:--|--:|:--|--:|--:|--:|
|pure|16384|bfla_saw4|65/139850 (0.046%)|0|0|
|pure|16384|hachi_saw4|—|10|10|
|pure|16384|all4|84/139850 (0.060%)|10|10|
|pure|65536|bfla_saw4|239/631590 (0.038%)|0|0|
|pure|65536|hachi_saw4|—|0|10|
|pure|65536|all4|226/631590 (0.036%)|0|10|
|draft|16384|bfla_saw4|65/139850 (0.046%)|0|0|
|draft|16384|hachi_saw4|—|10|10|
|draft|16384|all4|84/139850 (0.060%)|10|10|
|draft|65536|bfla_saw4|239/631590 (0.038%)|0|0|
|draft|65536|hachi_saw4|—|0|10|
|draft|65536|all4|226/631590 (0.036%)|0|10|

### Pure performance acceptance

| Check | Observed | Verdict |
|:--|:--|:--|
|16384 saw4_only vs none prefill|11.2101 vs 11.3560 s|PASS|
|16384 saw4_only vs none decode|70.4458 vs 62.5153 tok/s|PASS|
|16384 all4 vs saw4_only prefill|9.2284 vs 11.2101 s|PASS|
|16384 all4 vs saw4_only decode|64.1926 vs 70.4458 tok/s|FAIL|
|16384 bfla_saw4 vs none prefill|9.3197 vs 11.3560 s|PASS|
|16384 bfla_saw4 vs none decode|70.6558 vs 62.5153 tok/s|PASS|
|16384 all4 vs bfla_saw4 prefill|9.2284 vs 9.3197 s|PASS|
|16384 all4 vs bfla_saw4 decode|64.1926 vs 70.6558 tok/s|FAIL|
|16384 bfla_saw4 <5% drift|0.046%|PASS|
|16384 hachi_saw4 vs none prefill|11.1972 vs 11.3560 s|PASS|
|16384 hachi_saw4 vs none decode|63.8340 vs 62.5153 tok/s|PASS|
|16384 all4 vs hachi_saw4 prefill|9.2284 vs 11.1972 s|PASS|
|16384 all4 vs hachi_saw4 decode|64.1926 vs 63.8340 tok/s|PASS|
|16K hachi_saw4 ≤10 declines|10|PASS|
|16K hachi_saw4 vs saw4_only decode|63.8340 vs 70.4458 tok/s|FAIL|
|16384 leap_only vs none prefill|11.3332 vs 11.3560 s|PASS|
|16384 leap_only vs none decode|63.5299 vs 62.5153 tok/s|PASS|
|16384 all4 vs leap_only prefill|9.2284 vs 11.3332 s|PASS|
|16384 all4 vs leap_only decode|64.1926 vs 63.5299 tok/s|PASS|
|16384 all4 vs none prefill|9.2284 vs 11.3560 s|PASS|
|16384 all4 vs none decode|64.1926 vs 62.5153 tok/s|PASS|
|16K all4 ≤10 declines|10|PASS|
|16K all4 vs saw4_only decode|64.1926 vs 70.4458 tok/s|FAIL|
|16384 all4 <5% drift|0.060%|PASS|
|65536 saw4_only vs none prefill|94.1176 vs 96.6249 s|PASS|
|65536 saw4_only vs none decode|63.4417 vs 38.8845 tok/s|PASS|
|65536 all4 vs saw4_only prefill|57.7490 vs 94.1176 s|PASS|
|65536 all4 vs saw4_only decode|65.9862 vs 63.4417 tok/s|PASS|
|65536 bfla_saw4 vs none prefill|57.6631 vs 96.6249 s|PASS|
|65536 bfla_saw4 vs none decode|63.4166 vs 38.8845 tok/s|PASS|
|65536 all4 vs bfla_saw4 prefill|57.7490 vs 57.6631 s|FAIL|
|65536 all4 vs bfla_saw4 decode|65.9862 vs 63.4166 tok/s|PASS|
|65536 bfla_saw4 <5% drift|0.038%|PASS|
|64K bfla_saw4 <65 s prefill|57.6631 s|PASS|
|65536 hachi_saw4 vs none prefill|94.3882 vs 96.6249 s|PASS|
|65536 hachi_saw4 vs none decode|64.8824 vs 38.8845 tok/s|PASS|
|65536 all4 vs hachi_saw4 prefill|57.7490 vs 94.3882 s|PASS|
|65536 all4 vs hachi_saw4 decode|65.9862 vs 64.8824 tok/s|PASS|
|65536 leap_only vs none prefill|96.9158 vs 96.6249 s|FAIL|
|65536 leap_only vs none decode|42.3757 vs 38.8845 tok/s|PASS|
|65536 all4 vs leap_only prefill|57.7490 vs 96.9158 s|PASS|
|65536 all4 vs leap_only decode|65.9862 vs 42.3757 tok/s|PASS|
|65536 all4 vs none prefill|57.7490 vs 96.6249 s|PASS|
|65536 all4 vs none decode|65.9862 vs 38.8845 tok/s|PASS|
|65536 all4 <5% drift|0.036%|PASS|
|64K all4 <65 s prefill|57.7490 s|PASS|

### Why 16K HachiWare decode still trails SAW4

Removing the decline loop does not remove the successful seal at row 16,384. The table below is diagnostic; no interval is dropped from the headline decode rates.

| Pass | Arm | Mean before boundary (ms) | Boundary interval (ms) | Mean after boundary (ms) | Median (ms) | Full decode tok/s |
|:--|:--|--:|--:|--:|--:|--:|
|K-021|saw4_only|14.502|12.806|14.200|14.059|70.5779|
|K-021|hachi_saw4|13.911|206.880|14.238|14.043|64.2151|
|K-021|all4|13.675|203.756|13.996|13.801|65.3161|
|K-022|saw4_only|14.401|13.950|14.257|14.078|70.4458|
|K-022|hachi_saw4|14.451|204.424|14.219|14.074|63.8340|
|K-022|all4|14.132|215.441|14.083|13.807|64.1926|

### Dual-corpus 16K teacher-forced logits

17 samples (prompt + 16 teacher-forced decode); compare each arm against `none` on the same corpus. Thresholds unchanged: mean KL ≤0.01; max KL ≤0.1; top-1 ≥0.95. A quality failure is not a pass.

| Corpus | Arm | Mean KL | Max KL | Top-1 | Quality |
|:--|:--|--:|--:|--:|:--|
|xiyouji16k|saw4_only|0.050876914|0.196966978|0.882352941 (15/17)|FAIL|
|xiyouji16k|bfla_saw4|0.0807133711|0.541398834|0.823529412 (14/17)|FAIL|
|xiyouji16k|hachi_saw4|0.0501098912|0.147557087|0.882352941 (15/17)|FAIL|
|xiyouji16k|leap_only|0.0365955857|0.204882409|0.941176471 (16/17)|FAIL|
|xiyouji16k|all4|0.0613340421|0.365673493|0.823529412 (14/17)|FAIL|
|legacy16k|saw4_only|0.0469851867|0.324224396|0.882352941 (15/17)|FAIL|
|legacy16k|bfla_saw4|0.127711378|0.517821036|0.941176471 (16/17)|FAIL|
|legacy16k|hachi_saw4|0.0938004503|0.650465|0.823529412 (14/17)|FAIL|
|legacy16k|leap_only|0.00911300284|0.0667106595|0.941176471 (16/17)|FAIL|
|legacy16k|all4|0.159232179|0.839843013|0.882352941 (15/17)|FAIL|

### Engineering gates

```text
GATE PASS verify_modules 18/18
GATE PASS turboquant_gpu 100% tests passed, 0 tests failed out of 8
GATE PASS leapquant 100% tests passed, 0 tests failed out of 23
GATE PASS leapquant_gdn_gpu_direct exit=0
GATE PASS hachiware_host 100% tests passed, 0 tests failed out of 23
GATE PASS core 100% tests passed, 0 tests failed out of 4
GATE PASS core 100% tests passed, 0 tests failed out of 4
GATE PASS bench_modules_test 8/8 exit=0
GATE PASS core 100% tests passed, 0 tests failed out of 4
GATE PASS bench_modules_test 8/8 exit=0
GATE PASS polystrata_baseline_test 4/4 exit=0
GATE PASS help_toggle_off[HERD_MODULES=none] exit=2 zero_seam
GATE PASS help_toggle_off[HERD_MODULES=turboquant-kv] exit=2 zero_seam
GATE PASS help_toggle_off[HERD_MODULES=leapquant-v3] exit=2 zero_seam
91/91 PASS
LeapQuant direct output rel_l2=0.00053166 <= 0.001002, state rel_l2=0.000815359 <= 0.001942: PASS
```

Build included `herd-dflash2-tap-validate-test`. The BFLA adversarial test checks the planted omitted needle and score-neutral query motion against stored SAW4 keys and a dense causal oracle. The Hachi test checks a physical BO decline, no retry before the next frontier, and admission at that frontier.

Pinned upstream `d62dfacbe185dfbb447e79c5fb1091ae189afc64`; upstream porcelain empty. Final idle VRAM: 17182720 bytes.

## Historical K-013 showdown (not the current binary)

# K-013 final showdown: 8-arm 16K + 7-arm 64K live RX 6800 (gfx1030) scoreboard

- binary `build/wip-sage/upstream/strata-poly` md5 `de486579f29baa87807987a1cd83a941` (probe.py re-verifies before every arm)
- greedy, one model load per arm, native `/usr/bin/flock -o /tmp/polystrata-wip-sage-gpu.lock`
- `--max-context 32768|131072 --kv q8_0 --vram-reserve-mib 512 --expert-gpu-reserve-mib 0 --batch 0 --serve`
- every module arm carries `resident-trim`; `none_rtrim` is the apples-to-apples control, `none` the zero-seam native baseline
- `x none` / `x trim` columns are ratios (>1 faster for tok/s, <1 faster for wall ms/prefill s); `—` = baseline itself

### Landed optimizations integrated in gen=3 (scope and evidence)

- **K-011 Rank-80 Split-RoPE:** packed decode handles `n=1..8`; standalone paired 64K tests at `n=1,4,8` beat SAW4 and Q8_0. The final `n=8` rerun was `1.740x` vs SAW4 (`/tmp/polystrata_gen2_prof/final-scoped.log`); paired `n=4` Q8_0 `32.086529` / Hachi `6.606602 ms` is approximately `4.86x` (`/tmp/polystrata_gen2_prof/paired.log`). These are isolated attention benchmarks, not whole-model speedups. Exact-recent continuation rewind retains sealed graph recordings while updating the live cutoff; reseal still invalidates stale recordings. VMM fresh-prefix remaps batch the former 20 plane settles into one. Live Rank-80 does **not** close T-048 (see parity table).
- **K-012 LeapQuant V3:** swizzled/vectorized commit preserves reduction order and paired output/state bytes. On the fixed-input 30-layer × 40-head benchmark the `n=4` commit was `4.332351 ms` (about `4.33 ms`); reference output/state rel_l2 `0.000998663 / 0.00194152` (output about `0.000999`). These are standalone results, not native-speed or end-to-end equivalence claims; source: `features/leapquant-v3/LEAP-STATE.md`, bit-exact commit speedup section.
- **K-007 BFLA:** decode skips prototype work; the sparse prefill catches up from resident decoded keys and rewind clamps/invalidates the index. Standalone attention graphs showed zero added decode work; resident-source prototypes are **not** bit-identical to the old original-FP32 eager baseline. Historical K-010 64K live compact FP16 HSS BFLA prefill was approximately `1.29x` vs native (`97.59 / 75.64 s`); that is a prior run, not the gen=3 ratio. Current gen=3 64K `saw4_only` / `bfla_saw4` steady tok/s are `112.99 / 113.98`, while 16K parity and throughput regressions remain visible below. Evidence: K-007 and K-010 delivery reports, `/tmp/polystrata_final_showdown/scoreboard.md`, and current raw logs.
- **K-002 safe Hachi rewind:** exact-recent rewind preserves the sealed prefix; earlier rewind remaps/restores retained prefix before discarding the seal, but SCB/EB middle reconstruction is lossy, not exact. K-011 subsequently retained valid sealed graphs for recent continuation rewind and still invalidates before reseal. Current continuation/reset results are in the tables; they do not prove every possible rewind geometry. Evidence: K-002 and K-011 delivery reports.

## 16K (16,384-token prompt)

| arm | READY MiB | peak MiB | cold prefill s (x none / x trim) | cold GEN16 tok/s (x none, x trim) | cold wall ms (x none, x trim) | cold drafts | reset `GEN 1 3` engine ms / wall ms | warm prefill s | warm GEN16 tok/s | warm drafts | steady prefill ms (reused) | steady GEN128 tok/s (x none, x trim) | steady drafts | steady engine s | steady wall ms (x none, x trim) | exit |
|:--|--:|--:|:--|:--|:--|:--|:--|--:|--:|:--|:--|:--|:--|--:|:--|:--|
| `none` | 15536.12 | 15557.88 | 11.8705 (1.0000x / 1.0058x) | 131.15 (1.0000x, 1.0148x) | 12007.2 (1.0000x, 1.0059x) | 14/14 | 70.0 / 3595.8 | 13.870 | 86.63 | 13/18 | 27.3 (16383) | 160.88 (1.0000x, 1.0106x) | 107/113 | 0.8229 | 3520.4 (1.0000x, 4.1790x) | 0 |
| `none_rtrim` | 15536.12 | 15557.88 | 11.8025 (0.9943x / 1.0000x) | 129.24 (0.9854x, 1.0000x) | 11936.9 (0.9941x, 1.0000x) | 14/14 | 71.5 / 85.5 | 11.598 | 91.27 | 13/18 | 27.5 (16383) | 159.20 (0.9896x, 1.0000x) | 107/113 | 0.8315 | 842.4 (0.2393x, 1.0000x) | 0 |
| `saw4_only` | 15361.38 | 15383.11 | 11.5957 (0.9769x / 0.9825x) | 79.01 (0.6024x, 0.6113x) | 11807.9 (0.9834x, 0.9892x) | 9/9 | 73.4 / 78.5 | 11.372 | 140.97 | 9/9 | 31.2 (16383) | 172.09 (1.0697x, 1.0810x) | 104/107 | 0.7750 | 784.9 (0.2230x, 0.9317x) | 0 |
| `bfla_saw4` | 15361.39 | 15385.23 | 10.9692 (0.9241x / 0.9294x) | 68.76 (0.5243x, 0.5320x) | 11211.7 (0.9337x, 0.9392x) | 0/0 | 71.0 / 75.5 | 10.745 | 72.43 | 0/0 | 25.9 (16383) | 71.72 (0.4458x, 0.4505x) | 11/26 | 1.8107 | 1820.7 (0.5172x, 2.1613x) | 0 |
| `hachi_saw4` | 15201.06 | 15413.40 | 11.9497 (1.0067x / 1.0125x) | 69.78 (0.5321x, 0.5399x) | 12192.1 (1.0154x, 1.0214x) | 0/0 | 78.9 / 81.9 | 11.665 | 69.78 | 0/0 | 49.8 (16383) | 74.48 (0.4630x, 0.4678x) | 11/24 | 1.7684 | 1778.1 (0.5051x, 2.1108x) | 0 |
| `leap_only` | 15446.09 | 15469.89 | 11.8609 (0.9992x / 1.0049x) | 118.78 (0.9057x, 0.9191x) | 12006.0 (0.9999x, 1.0058x) | 14/14 | 56.7 / 69.4 | 11.638 | 87.29 | 13/18 | 25.8 (16383) | 149.74 (0.9308x, 0.9406x) | 109/113 | 0.8806 | 897.1 (0.2548x, 1.0649x) | 0 |
| `saw4_bfla_leap` | 15271.34 | 15297.47 | 11.0061 (0.9272x / 0.9325x) | 125.10 (0.9539x, 0.9680x) | 11143.5 (0.9281x, 0.9335x) | 14/14 | 59.3 / 69.4 | 10.789 | 91.38 | 13/18 | 23.9 (16383) | 133.39 (0.8291x, 0.8379x) | 106/106 | 0.9835 | 996.4 (0.2830x, 1.1828x) | 0 |
| `all4` | 15111.02 | 15323.75 | 11.3445 (0.9557x / 0.9612x) | 127.08 (0.9690x, 0.9833x) | 11480.1 (0.9561x, 0.9617x) | 14/14 | 62.8 / 72.8 | 11.191 | 78.24 | 13/18 | 53.5 (16383) | 166.39 (1.0342x, 1.0452x) | 105/112 | 0.8228 | 834.7 (0.2371x, 0.9909x) | 0 |

Parity / determinism / Hachi-VMM counters:

| arm | cold first16 vs none | cold full vs none | warm==cold | warm first16 vs cold | warm==none | steady first16 vs none | steady full vs none | Hachi sealed | seal layers | punches | punched MiB | net saved MiB |
|:--|--:|:--|:--|--:|:--|--:|--:|--:|--:|--:|--:|
| `none` | 16/16 | True | True | 16/16 | True | 16/16 | 128/128 | 0 | [] | 0 | 0.00 | 0.00 |
| `none_rtrim` | 16/16 | True | True | 16/16 | True | 16/16 | 128/128 | 0 | [] | 0 | 0.00 | 0.00 |
| `saw4_only` | 0/16 | False | True | 16/16 | False | 0/16 | 1/128 | 0 | [] | 0 | 0.00 | 0.00 |
| `bfla_saw4` | 0/16 | False | True | 16/16 | False | 0/16 | 0/128 | 0 | [] | 0 | 0.00 | 0.00 |
| `hachi_saw4` | 0/16 | False | True | 16/16 | False | 0/16 | 0/128 | 20 | [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] | 20 | 160.00 | 47.50 |
| `leap_only` | 16/16 | True | True | 16/16 | True | 16/16 | 128/128 | 0 | [] | 0 | 0.00 | 0.00 |
| `saw4_bfla_leap` | 16/16 | True | True | 16/16 | True | 16/16 | 128/128 | 0 | [] | 0 | 0.00 | 0.00 |
| `all4` | 16/16 | True | True | 16/16 | True | 16/16 | 127/128 | 20 | [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] | 20 | 160.00 | 47.50 |

## 64K (65,536-token prompt)

| arm | READY MiB | peak MiB | cold prefill s (x none / x trim) | cold GEN16 tok/s (x none, x trim) | cold wall ms (x none, x trim) | cold drafts | steady prefill ms (reused) | steady GEN64 tok/s (x none, x trim) | steady drafts | steady engine s | steady wall ms (x none, x trim) | exit |
|:--|--:|--:|:--|:--|:--|:--|:--|:--|:--|--:|:--|:--|
| `none` | 15238.63 | 15842.18 | 96.4515 (1.0000x / 0.9898x) | 58.29 (1.0000x, 0.9858x) | 96738.8 (1.0000x, 0.9899x) | 14/14 | 38.4 (65535) | 65.68 (1.0000x, 0.9707x) | 55/60 | 1.0128 | 3949.8 (1.0000x, 1.0289x) | 0 |
| `none_rtrim` | 15238.63 | 15842.30 | 97.4425 (1.0103x / 1.0000x) | 59.13 (1.0144x, 1.0000x) | 97727.4 (1.0102x, 1.0000x) | 14/14 | 37.6 (65535) | 67.66 (1.0301x, 1.0000x) | 55/60 | 0.9835 | 3838.8 (0.9719x, 1.0000x) | 0 |
| `saw4_only` | 15216.83 | 15569.17 | 94.0106 (0.9747x / 0.9648x) | 94.84 (1.6270x, 1.6039x) | 94191.9 (0.9737x, 0.9638x) | 14/14 | 38.7 (65535) | 112.99 (1.7203x, 1.6700x) | 55/60 | 0.6051 | 618.1 (0.1565x, 0.1610x) | 0 |
| `bfla_saw4` | 15216.83 | 15587.41 | 75.5492 (0.7833x / 0.7753x) | 97.50 (1.6727x, 1.6489x) | 75726.2 (0.7828x, 0.7749x) | 14/14 | 42.3 (65535) | 113.98 (1.7354x, 1.6846x) | 55/60 | 0.6038 | 616.6 (0.1561x, 0.1606x) | 0 |
| `hachi_saw4` | 15216.13 | 15606.47 | 94.8568 (0.9835x / 0.9735x) | 86.11 (1.4773x, 1.4563x) | 95057.6 (0.9826x, 0.9727x) | 12/14 | 45.6 (65535) | 120.71 (1.8379x, 1.7841x) | 51/58 | 0.5758 | 589.8 (0.1493x, 0.1536x) | 0 |
| `leap_only` | 15148.58 | 15852.39 | 98.4324 (1.0205x / 1.0102x) | 67.77 (1.1626x, 1.1461x) | 98680.4 (1.0201x, 1.0098x) | 14/14 | 47.3 (65535) | 73.04 (1.1121x, 1.0795x) | 55/60 | 0.9235 | 936.3 (0.2370x, 0.2439x) | 0 |
| `all4` | 15126.08 | 15558.75 | 76.4899 (0.7930x / 0.7850x) | 107.31 (1.8410x, 1.8148x) | 76652.2 (0.7924x, 0.7843x) | 14/14 | 46.7 (65535) | 130.16 (1.9817x, 1.9237x) | 55/60 | 0.5384 | 551.5 (0.1396x, 0.1437x) | 0 |

Parity / determinism / Hachi-VMM counters:

| arm | cold first16 vs none | cold full vs none | warm==cold | warm first16 vs cold | warm==none | steady first16 vs none | steady full vs none | Hachi sealed | seal layers | punches | punched MiB | net saved MiB |
|:--|--:|:--|:--|--:|:--|--:|--:|--:|--:|--:|--:|
| `none` | 16/16 | True | — | — | — | 16/16 | 64/64 | 0 | [] | 0 | 0.00 | 0.00 |
| `none_rtrim` | 16/16 | True | — | — | — | 16/16 | 64/64 | 0 | [] | 0 | 0.00 | 0.00 |
| `saw4_only` | 16/16 | True | — | — | — | 16/16 | 64/64 | 0 | [] | 0 | 0.00 | 0.00 |
| `bfla_saw4` | 16/16 | True | — | — | — | 16/16 | 64/64 | 0 | [] | 0 | 0.00 | 0.00 |
| `hachi_saw4` | 15/16 | False | — | — | — | 15/16 | 63/64 | 10 | [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] | 10 | 320.00 | 100.63 |
| `leap_only` | 16/16 | True | — | — | — | 16/16 | 64/64 | 0 | [] | 0 | 0.00 | 0.00 |
| `all4` | 16/16 | True | — | — | — | 16/16 | 64/64 | 10 | [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] | 10 | 320.00 | 100.63 |



### 16K teacher-forced logits (17 samples, reference none)

Thresholds: mean KL ≤ 0.01, max KL ≤ 0.1, top-1 ≥ 0.95. All five quality comparisons FAIL; accuracy does not block development and thresholds are unchanged.

| arm | mean KL | max KL | top-1 | quality |
|---|---:|---:|---:|---|
| saw4_only | 0.0699251055 | 0.707368536 | 0.882352941 (15/17) | FAIL |
| bfla_saw4 | 0.106874951 | 0.611904645 | 0.882352941 (15/17) | FAIL |
| hachi_saw4 | 0.0899235945 | 0.738069591 | 0.823529412 (14/17) | FAIL |
| leap_only | 0.02022893 | 0.0887125117 | 1 (17/17) | FAIL |
| all4 | 0.103152447 | 0.639614956 | 0.941176471 (16/17) | FAIL |

The captured Hachi logits logs report `rK=80 rV=96` and `pre_rope=1` at `pos=16385` (Rank-80 Pre-RoPE active). Fresh logits binary md5 `df4992afb7a57b32638326644cfef9b3`; engine md5 `de486579f29baa87807987a1cd83a941`. Evidence and raw logs: `/tmp/polystrata_gen3_final/`. Gates: verifier 18/18, GPU CTests 8/8, LeapQuant 23/23, HachiWare host 23/23, core/BFLA 4/4, bench Python 8/8, baseline Python 4/4, toggle-OFF zero-seam 3/3: 91/91. Toggle help exits 2 as expected.

T-048 remains: 64K hachi_saw4 cold 15/16, steady 63/64 vs none. T-050 engine reset hachi_saw4 78.9 ms and all4 62.8 ms (<80 ms). 16K all4 steady 127/128; all arms cold==warm, not all match none. 16K Hachi punch totals cover two sealing cycles, not ten unique layers. The historical sections below are not current measurements; defaults remain unchanged and quality failures preclude a quality-pass claim. Independent QA must cross-check raw logs and gates without repeating model loads.


## 从这里构建

仓库根目录是唯一入口。分支 `wip` 保留当前产品代码、四条实验线及定向
验收；上游子模块仍固定且未改。使用 RX 6800/gfx1030、GNU C/C++、
ROCm 10.2 和 Ninja 的单一配置：

```sh
git switch wip
cmake --preset wip-sage
cmake --build --preset wip-sage
bash tools/delivery_smoke.sh
```

正常引擎输出为 `build/wip-sage/upstream/strata-poly`。调研和私有回放
也从同一构建图选择目标，不再为它们另建配置。私有入口包装器只进各自的
诊断镜像，不进正常引擎。启停已接入的模块用运行时选择，而不是换编译
目录；关模块做对照还须清除独立的环境开关（如 YaRN）。
过去文档里带专用镜像或手工编译的记录是历史证据，不是构建入口。

历史轮次交接验证（非 gen=3 当前结果）：根配置生成成功；`build/wip-sage` 完整增量重编成功（`HERD_FEATURES`
现含 `leapquant-v3`，含 `turboquant-kv`），产出
`strata-poly`（md5 `9266348a11e1823f75f458cc9405f8fb`）与
`herd-sage-logits`（md5 `40839b8228c5e290c2a3ccb920aaf625`）及全部 herd 测试目标。
`tools/delivery_smoke.sh` 通过；**7 个** GPU 单测（`herd.vmm_kv_plane` / `saw4_codec` /
`bfla_prefill` / `hachi_attention` / `leapquant_gdn_gpu` / `turbo3_overhaul` / `turbo3_attention`）与
`tools/bench_modules_test.py` **8/8** 均全绿；`tools/verify_modules.py` **14/18**，4 项失败与
`git archive HEAD` 纯净归档一致（既有，非本轮引入）。**8 个**改动过的 L2 TU 在
`-fsyntax-only -Wall -Wextra` 下 **0 条可执行告警**（含新增 `vmm_kv_plane.hip`；剩余 2 条均为上游
`runtime.hpp:83` 的只读 `nodiscard`）。已跑真机 RX 6800 V4 真实物理显存回收实测（见下方
「真机实测」与 checkpoint）；未改服务默认、未重启部署服务。

## 历史验收（非 gen=3；以下 md5 与门禁均为历史轮次记录）

原始证据：`/tmp/polystrata_final_e2e/{none,bfla_no_hachi,all4}.log` + `summary.json`
（同一二进制、逐请求 `DONE` 与逐 token 墙钟）。

- 二进制：`build/wip-sage/upstream/strata-poly` md5 `8f4d349f0cea12d1f6d292759131bbfe`；
  `cmake --build build/wip-sage --target strata-poly -j4` 无待办、exit 0。
- 上游：`git -C third_party/upstream status --porcelain` 为空，HEAD
  `d62dfacbe185dfbb447e79c5fb1091ae189afc64`（零改上游）。
- 运行卫生：RX 6800 空闲基线显存 `101,982,208 B`（本卡复测仍为该值），无残留 `strata-poly`；
  三臂 `exit 0` 后的终态显存分别为 `none` `128,573,440 B`、`bfla_no_hachi` `101,982,208 B`、
  `all4` `101,982,208 B`（仅 `none` 未完全回到基线，如实记录，不作「三臂均回基线」的断言）。
- **自动门禁 88/88 PASS**：`tools/verify_modules.py` **18/18**、`tools/bench_modules_test.py` 8/8、
  baseline 4/4、TurboQuant GPU 8/8、LeapQuant 23/23、HachiWare 23/23、core/BFLA 4/4；
  另 3/3 关模块 0-seam 检查（`none`=0、`bfla_no_hachi`=17、`all4`=18 = 14 `turboquant-kv` + 4 `leapquant-v3`，零冲突）。

真机 16K 三臂（RX 6800，`--max-context 32768 --kv q8_0 --vram-reserve-mib 512
--expert-gpu-reserve-mib 0 --batch 0`；每臂 `GEN 16` → `GEN 1` 预热 → `GEN 16`，`reused=0` 全程重读 16,384 token）：

| 臂 | 冷 prefill (ms) | 冷 decode (ms → tok/s) | 冷 drafts | 暖 prefill (ms) | 暖 decode (ms → tok/s) | 暖 drafts | READY VRAM (B) | 冷活动 (B) | 暖活动 (B) | 退出终态 (B) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `none` | 11489.8 | 129.5 → 123.55212355212355 | 14/14 | 13707.8 | 171.2 → 93.45794392523365 | 13/18 | 16375607296 | 16398147584 | 16398213120 | 128573440 |
| `bfla_no_hachi` | 13129.5 | 346.9 → 46.122801960219086 | 14/14 | 15544.2 | 440.7 → 36.30587701384162 | 13/18 | 16097964032 | 16166207488 | 16166273024 | 101982208 |
| `all4` | 16717.4 | 568.5 → 28.14423922603342 | 14/14 | 18727.4 | 743.8 → 21.511158913686476 | 13/18 | 15929851904 | 16105189376 | 16105283584 | 101982208 |

- VRAM 换算（与上表同一字节数，2 位小数）：READY 15,617.01 / 15,352.21 / 15,191.89 MiB；
  冷活动 15,638.49 / 15,417.30 / 15,359.11 MiB；暖活动 15,638.55 / 15,417.36 / 15,359.20 MiB；
  退出终态 122.62 / 97.26 / 97.26 MiB；空闲基线 `101,982,208 B` = 97.26 MiB。
- 三臂冷、暖两次 `GEN 16` 的 **first16 全部与 native 逐位一致**
  （`2,18202,2495,450,39,13936,9306,288,558,220,113927,271,550,220,124843,101706`）；
  每臂冷/暖两条 `DONE` 行的 16 个 token 完全相同，`reused=0`（全程重读 16,384 token）。
- **同条件对比（冷对冷、暖对暖；基线为 K-027 同一 16K 协议、Split-K 之前，
  `/tmp/polystrata_t059_verify/all4.json`）**：`all4` 冷
  `21.598272138228946 → 28.14423922603342 tok/s`（+30.3%）、暖
  `14.751982297621243 → 21.511158913686476 tok/s`（+45.8%）。K-029 曾把暖 `21.511` 与冷 `21.598`
  直接相比而判负；配对同条件后冷、暖两个条件均为改善。更早的预热记录
  `15.163002274450339 tok/s`（`/tmp/polystrata_t059_verify/no_graph_evict/all4.json`）对本次暖
  `21.511` 为 +41.9%；冷 `28.144` 对旧预热 `15.163` 的 +85.6% 属跨条件，不作提速结论。
- **prefill**：`all4` `16717.4 ms`（冷）/ `18727.4 ms`（暖）对历史生产日志 `24.857 s` 为
  −32.7% / −24.7%，但配对同条件仍是 `none` `11489.8 ms` 的 1.45×、`none` 暖 `13707.8 ms` 的 1.37×
  ⇒ 未达生产速度，`all4` 保持 opt-in。
- `all4` 相对 `none`：READY −445,755,392 B（−425.11 MiB）、冷活动 −292,958,208 B（−279.39 MiB）、
  暖活动 −292,929,536 B（−279.36 MiB）。

**粗大误差修复（本轮已完成并复验）**

- `K-012` LeapQuant：FP16 残差尺度下溢——原先被舍入成 0 的 scale 又被替换成 1，抹掉了本可表示的
  小值；改为保留下溢后的可表示值并补 GPU 回归。`K-020` 受控 A/B（固定输入、每步重建状态、
  5 预热 + 60 次 HIP event、正/反两序）确认只保留 paired reduction 与两处 FP16 修正（`readout.hip` 未改）；
  LeapQuant 23/23 CTest 通过，GPU 输出 rel_l2 `0.00100165` / state rel_l2 `0.00194163`。
- `K-014` HachiWare：INT8 收窄前先饱和、非法观察窗几何直接拒绝驱逐、删除不可达的 Q8-V unseal 路径；
  FP64 稠密重建 rank 80/96 最大误差 `6.60e-8`（`n_rot=64`）/ `8.15e-8`（`n_rot=256`）。
- `K-025`/`K-027` HachiWare：rewind 后仍可能命中嵌入旧封存几何/路由/指针的录制图键，unseal 一步
  又可能复用普通稠密图绕过直接封存。修复在 `features/turboquant-kv/src/seams.cpp:425-429`
  （rewind 丢弃封存相关录制）与 `:465-476`（区分 dense / seal-pending / sealed 图键），并把 SCB 均值
  与 EB 打分中的跨块无序 FP32 累加改为固定顺序归约（`hachi_attention.hip:347-390, 525-543,
  2256-2262, 2312-2319`）。回归 `hachi_attention_test.cpp:933-1019`（初始映射上 seal+punch 另一份
  payload，再 reset/remap/re-prefill/reseal 三次逐字节比对）实测
  `PASS: cold and remapped Hachi reseals decode bit-exactly`；上述三臂即其冷/暖一致性的活体验证。

**论文复杂度削减（本轮已完成）**

- `K-013` BFLA 打包稀疏 prefill：同 tile 内 80 次 QK + 80 次 WV 调度并为 1+1（16 Q × 16,384 键、
  保留 5,120、80 个不连续 run），稀疏注意力 `5.074 → 0.902 ms`（**5.63×**）；单 tile 聚合
  `QK 2.943 → 0.065 ms`、`WV 0.888 → 0.769 ms`、合计 `3.831 → 0.835 ms`（`score_means`
  `38.945 → 35.718 µs`，端到端规划中位 `374.048 → 368.918 µs`）。BFLA 原型改 INT8 有符号子块均值：
  `32 → 16.25 B/token`（16K `524,288 → 266,240 B`、64K `2,097,152 → 1,064,960 B`、
  256K `8,388,608 → 4,259,840 B`，10 层 `80 → 40.625 MiB`）；实测 16K 含 score scratch 的分配
  `542,720 → 282,624 B`。score 与 weight 共用同一 tile，5,120 键 × 16 Q × 16 heads 口径
  `10 → 5 MiB`（另有界行映射：本例 20 KiB、上限 128 KiB），引擎分配上限不变。codec 行宽不变
  （SAW 528 / Turbo3V+Q8K 744 / Turbo4K3V 464 vs native Q8 1,088 B/token/层）。
- `K-014` HachiWare 封存工作区：`17,106,944 → 2,623,488 B/层`（17.11 → 2.62 MB，**−84.7%**），
  compact payload 5,367,936 B 不变（dense 逻辑 8,650,752 B）；16K 暖封存中位 `277.163 → 265.263 ms`、
  GPU decode `26.627 → 24.421 ms`（单层隔离测量，不是 Sage TTFT 或服务吞吐）。
- `K-028` HachiWare Split-K FlashDecoding：`O(N) → O(N/S + log S)` 且保持确定性有序合并；
  4K `59.961 → 5.770 ms`/10 层步（**10.39×**）、16K `243.356 → 22.364 ms`（**10.88×**），
  单 slice 共享工作区 524,256 B、两槽合计 1,048,512 B（< 1 MiB）。
- `K-011`/`K-020` LeapQuant：合并 key/query 块归约后的受控固定输入 A/B/C（A=`67e81b9` 基线、
  B=仅加两处 FP16 修正、C=当前核），首序/反序 decode `A 0.032111/0.031617`、`B 0.031933/0.036825`、
  `C 0.034638/0.030247 ms`；prefill `A 4.433128/4.432358`、`B 4.745153/4.742823`、
  `C 4.611852/4.611438 ms`。decode 属轮次噪声，prefill C 快于 B、慢于 A——如实保留，不外推。

**诚实残留（未关闭）**

- `T-019` HachiWare 的 `HERD_HACHI_AUTO_ROUTE` 只是**运行期路由控制**（比较两物理头的 SCB
  解释方差与 EB 保留率），不消费离线校准分数、不认证 calibrated map、也不实现论文的 anchor
  refresh 与 active budget；离线校准/held-out 评估仍未做。
- `T-032` prompt 末 token（prompt-terminus）的封存/规划边界口径仍是开放项，本轮未重测、未裁决。
- `T-035` LeapQuant 论文 Eq.7 key-row smoothing 的 §8.2 消融门未做：须先有 smoothing on/off 与
  量化轴/粒度消融才谈格式或质量结论（存储代价为 128 FP16 key-row 因子 `+256 B/head`，
  41,024 → 41,280 B/head，+0.624%）。
- `T-063` 16K 稠密 SAW4 的 top-2 logit 间距窄（`2` 与 `271` 之间 margin 很小），
  确定性/边界容错仍需专门证据。
- 生产默认不变：`HERD_MODULES=turboquant-kv`、`HERD_TQ_KV=turbo4k3v`，BFLA/Hachi/Leap 仍 opt-in。

## 当前可用与未完成

- **正常产品**：保留 TurboQuant、YaRN、检查点缓冲池和专家常驻策略；
  服务的模块选择、模型路径和采样参数不改。WIP 配置中的引擎路径指向
  唯一构建输出；没有重启或部署服务。草稿解码的实验构件和直接包装入口
  不作为本分支正常服务的功能交付。**四个可选开关，默认全部关闭**：
  `HERD_TQ_KV=saw4k4v`（原版 K4/V4，质量候选）、`HERD_BFLA=1`（零拷贝块稀疏 prefill）、
  `HERD_HACHI=1`（SCB 低秩 + EB 稀疏历史压缩）、`HERD_LEAP=1`（GDN 原位压缩递推，
  需 `HERD_MODULES` 含 `leapquant-v3`），均需显式开启；关闭时走原路径、零开销。
- **四功能全通（本轮核心交付）**：SAW-K4V4 v2、BFLA V4、HachiWare V4、LeapQuant V5 已全部接入
  正常 `strata-poly` / `herd-sage-logits`，可单独启用、也可**同进程四合一全开**；
  v3 一轮把粗大误差压掉了一大截（512 `all4` 0.15651→**0.03922**，4K `all4` max KL
  1.56481→**0.24341**，SAW 则反超现网默认 24–33%），v4 一轮**把净 VRAM 节省从 0 做到真实可测**
  （`--batch 2` 启动省 **134.04 MiB**；16K `all4` 活动显存省 **254.90 MiB**，其中 10 层 VMM
  hole-punch 净 KV 省 **+28.83 MiB**）。
  四合一 `HERD_SEAM_TRACE=1` 报 **18 条 seam = 14（turboquant-kv，含 `head_key`）+ 4（leapquant-v3）零冲突**
  （Hachi 关的 `bfla_no_hachi` 为 17 条 = 13 + 4）；
  所有非法开关值 `bogus` 及 `saw4k4v+HERD_TURBOQUANT_DIAG_Q8=1` 均 `SIGABRT(134)` fail-closed。
- **SAW-K4V4 v2**：`Format::saw_h128_g128_k4v4_f16_v2`，**528 B/层/token**（K、V 同在 128 点
  Rademacher WHT 旋转域；每物理头 2 个 FP16 scale 即 G128；固定 3 候选 MSE 裁剪；禁码 `0x8`；
  非有限 `0x7c00` 哨兵），已完整接入正常 KV owner `features/turboquant-kv`（4 平面分配/存写/
  读取/persist，拷前整行校验失败 0 字节拷贝；prefill + short + D12-long + batched + graph replay），
  `HERD_TQ_KV=saw4k4v` 显式启用。**质量已反超现网默认**：512-token mean KL 0.02791
  （`turbo4k3v` 同 prompt 0.04169，−33%）、4096-token 0.02365（0.03111，−24%），top-1 更高；
  代价是每行 +64 B（528 vs 464）。默认仍维持 `turbo4k3v`，因为满口径吞吐与 262k 满载未测。
  v1（H16/G256，520 B）的记录保留为对照：其 mean KL 曾为 `turbo4k3v` 的 1.9–2.0×。
- **BFLA V4**：零拷贝 `KeySpan` 块稀疏 prefill 已接入自研 L2 prefill（直接跳块，
  无重打包/无 2 MiB 拷贝）。v3 用**每块 4×32 token 的有符号 FP16 子块均值原型**打分
  （保留 256 维方向性，不再退化成 [lo,hi] 盒的加权 L1）+ **每头保底 top-1** + 相对边距配额，
  并以**绝对位置对齐 32 token 单锚点**规划（`protected_tail` 默认 `0`、`keep_ratio` 默认 0.35）
  ⇒ 选择只依赖该 token 之前的前缀，**P0 因果泄漏与 chunk 边界分叉已消除**，
  含 `[herd-bfla]` 遥测与 `copy_seq` 槽失效。`HERD_BFLA=1` 显式启用（默认关、零开销）。
  代价如实记录：4K 上相对同 codec 稠密的 delta mean KL `+0.0549`（tq4）/`+0.0337`（saw），
  `kept` 41–72%，仍属有损近似，不作默认。**V4 索引瘦身**：去掉每块常驻 FP32 累加和，改为
  **每层仅 1 个活跃 32-token 部分子块 FP32 累加器（2 KiB/层，10 层共 20 KiB）** + 已完成子块直接
  写 FP16 均值 ⇒ 索引成本 `6144→2048 B/块/物理头`（**3.00× 下降**，4K 3.75→1.25 MiB、
  262k 240→80 MiB/序列），且保持任意切分逐元素归约顺序一致（零精度损失）；容量改为几何惰性增长。
  16K/32K 长 prefill 加速比仍未实测。
- **HachiWare V4（已接入正常引擎，真实净 VRAM 回收）**：在唯一 KV owner `features/turboquant-kv` 内，
  流式 `256×256` Gram + 块子空间迭代 SVD 的 **SCB 低秩子空间直接注意力** + **查询感知
  （SnapKV 观察窗）EB 行稀疏注意力** + 精确 sink/recent 在线 softmax 合并，100% 图回放安全
  （`at != nullptr` 读动态位置）。v3 关键修复：**把封存从 mid-prefill 推迟到首个 decode 步的真
  prompt 末尾**（每层缓存最后 16 条已旋转 query），默认 `eb_keep_ratio = 0.50`、`kMaxRank = 256`；
  修复 B1（前缀复用/回滚陈旧封存态）、B2（graph UAF：`reset()` 保留设备缓冲、只 `release()` 释放）、
  B3（`sum256` 广播槽竞态）、B5（rank-256 恒等）。**v4 把净 VRAM 从 0 变成真实回收**：
  - **SCB 因子 INT8 化**（每行 INT8 + FP16 scale），默认 `scb_rank_k=80 / scb_rank_v=96`
    ⇒ `(80+2)+(96+2)=180 B/tok/head`（< `turbo4k3v` 232 B、< SAW v2 264 B）；
  - **自包含 compact EB**：封存时把 `eb_head` 被保留行拷进 `d_eb_*`（单头、仅 kept 行），
    `decode_layer` 对 `[sink, seal_end-recent)` **完全不再读原 KV 平面**（被毒化测试证 100% 逐位一致）；
  - **exact sink+recent** 拷进 `d_exact_*`，使 `[0, seal_end)` 对两头全死；
  - **零临时分配的 EB 打分**（两遍在线 softmax，删掉 256 MiB `d_obs_logits`）；
  - **L2 `VmmKvPlane`（2 MiB PTE 块）VMM hole-punch**：封存成功后立即 `hipMemUnmap+hipMemRelease`
    被替代的中段 KV，真机 10/10 层 `punched=80.00 MiB - hachi=51.17 MiB = +28.83 MiB` 净 KV 节省，
    且 `hipMemGetInfo` 实时上升（HIP Graph 用 `rec_off_=2` 在 `run_direct()` 中封存、再恢复图捕获/回放）；
  - **`~Qwen35` 清理 seam（第 13 条）**、punched 缓存 `SAVE` fail-closed 拒收（`SERR io`，零 GPU fault）。
  `HERD_HACHI=1` 显式启用（默认关、零开销）。物理 KV 组 M2（路由/兄弟隔离/跨格式拒收）仍 6/6 host CTest PASS。
  V4 快速烟测：512 `saw+hachi` mean KL `0.02851`（15/17）、`all4` `0.02193`（16/17）；4096 `saw+hachi`
  `0.04167`（16/17）、`all4` `0.12891`（max `1.18603`，15/17），仍保持 opt-in，默认不启用。
- **LeapQuant V5（已接入正常引擎，真实净 VRAM 回收）**：正式 L2 模块 `features/leapquant-v3`，**4 条**与
  `turboquant-kv` 严格互斥的 `qwen35.cpp` seam（`Qwen35::recurrent_floats` / `gdn` / `gdn_block_pass` /
  `save_layer`），**Compact GDN State Stride** —— `recurrent_floats()` 返回压缩步长，使 30 层 GDN 状态
  按每 head **41,024 B**（`LQV5HEAD`，`W=12`、rank=4、组 4 INT8、每行 32 个 FP16 组缩放）而非上游
  65,536 B 分配/走址（**−37.4%/head**）；`rebind_compact_gdn_ptrs()` 在 `gdn`/`gdn_block_pass`/`save_layer`
  入口按压缩偏移重绑 `B.past/B.s`（覆盖 `Engine::alloc` 与每次 `take_bound` 重放，**不碰 `alloc_caches`⇒零冲突**），
  `gdn_block_pass` 用自旋锁保护的 2 MiB FP32 scratch 临时展开再压回，`save_layer` 直接存压缩层
  （`conversations.hpp:592` 自动拒收 `none` 的 `state_bytes`）。`HERD_LEAP=1` 显式启用（默认关、零开销）。
  真机 `herd-leapquant-gdn-gpu-test` 全 PASS：40 步 output rel_l2 `0.0010036`、state rel_l2 `0.0019742`
  （< 2.5e-3 门槛；`W=8` 曾 0.00277 越线，故回到 `W=12`）、rank sweep、batched/snap 逐位、NaN 哨兵。
  **真实省显存**：`--batch 2` 启动较 `none` 省 **134.04 MiB**（`vram_free_mib` 930→1064），
  `GEN4` 后仍净多出 **71.86 MiB** 空闲；`SAVE 90,313,204 B` 较原 134 MB 缩 33%，`none` 跨布局拒收。

对应代码中的 `HERD_TQ_KV=saw4k4v`、`HERD_BFLA=1`、`HERD_HACHI=1`、`HERD_LEAP=1` 已是可观察开关。
v4 起 HachiWare（VMM hole-punch + INT8 SCB + compact EB）与 LeapQuant（Compact GDN State Stride）
**已实现真实物理 VRAM 回收**，不再是 0；SAW v2 与 BFLA 的升默认仍需单独吞吐/满口径证据。
完整证据范围、真机实测表与重开条件集中在
[research/DELIVERY-CHECKPOINT.md](research/DELIVERY-CHECKPOINT.md)。
不把独立参考、专用镜像或只注册名称算正式集成。

- **V5.1/V5.2 论文精修 + 图安全 VMM（本轮新增）**：HachiWare V5.1（白化 INT8 SCB、Pre-RoPE 64-dim SVD、无量纲 auto_route、因果 EB、`head_key` 第 14 条 seam）、BFLA V5.1（`b=64/align=16/tail=128`、past-4 + Ratio-K、对数概率无下溢排序）、SAW v2.1（第 4 RMS 候选）、LeapQuant V5.2（`gdn_block` 只读删除重压缩、chunked prefill 2.65×）均已落地并通过 7/7 GPU 单测；默认 `--graphs ON` 下 16K `all4_v52` LIVE 省 **281 MiB**（10 层打洞 80 MiB/净 KV +28.79 MiB），引擎级 rewind 在 sink 内无损、中段 fail-closed。生产默认不变，4K `all4` 与 16K prefill 仍标 opt-in，详见下方 V5 节。

## 真机实测（RX 6800，17 样本 teacher-forced，真实离线 tokenizer prompt）

> **两套 prompt 集不可混用**：A 段是历史 17 样本集；B 段是 v2/v3 轮次使用的
> `/tmp/sage_smoke` 样本集（同一 prompt 上 `turbo4k3v` = 0.04169@512 / 0.03111@4096）。
> 只比同集合内的相对变化，不比跨集合的绝对值。

**A 段：历史 17 样本集（v1 里程碑，保留在案）**

| 上下文 | 臂 | mean_KL | max_KL | top-1 |
|---|---|---:|---:|---|
| 512 | `turbo4k3v` | 0.02841 | 0.0724 | 16/17 |
| 512 | `saw4k4v` v1（H16/G256，520 B） | 0.05404 | 0.1891 | 12/17 |
| 512 | `leap` v1 | 0.01486 | 0.06828 | 16/17 |
| 512 | `hachi` v1（rank64+EB0.25） | 0.17685 | 0.95592 | 13/17 |
| 512 | `all4` v1 | 0.18256 | 1.16606 | 11/17 |
| 6144 | `turbo4k3v` | 0.01015 | 0.0550 | 17/17 |
| 6144 | `saw4k4v` v1 | 0.01970 | 0.0670 | 14/17 |
| 16384 | `turbo4k3v` | 0.10054 | 1.0130 | 14/17 |
| 16384 | `saw4k4v` v1 | 0.19769 | 0.6557 | 12/17 |

**B 段：v3 质量压实（同集合同口径，v1→v3）**

| 上下文 | 臂 | 旧 | **v3** | top-1 | 相对 |
|---|---|---:|---:|---|---|
| 512 | `turbo4k3v`（参照） | — | 0.04169 | 15/17 | 现网默认 |
| 512 | `saw4k4v` v2 | 0.04404 | **0.02791** | 16/17 | −36.6%，**低于 `turbo4k3v` 33%** |
| 512 | `turbo4k3v + HACHI` | 0.12255 (max 0.687) | **0.06585** (max 0.426) | 15/17 | −46% |
| 512 | `leap`（LQV4，组4/rank4；v3 历史） | 0.01119 | **0.01125** | 17/17 | top-1 满分 |
| 512 | `all4` | 0.15651 (max 0.826) | **0.03922** (max 0.268) | 15/17 | −74.9% |
| 4096 | `turbo4k3v`（参照） | — | 0.03111 | 14/17 | 现网默认 |
| 4096 | `saw4k4v` v2 | — | **0.02365** | 15/17 | 低于 `turbo4k3v` 24.0% |
| 4096 | `turbo4k3v + BFLA v3` | v2 0.06493 | 0.07574 (max 0.240) | 13/17 | delta vs 稠密 +0.0549 |
| 4096 | `saw v2 + BFLA v3` | v2 0.05508 | 0.05780 (max 0.187) | 15/17 | delta vs 稠密 +0.0337 |
| 4096 | `turbo4k3v + HACHI v3` | — | 0.05693 (max 0.171) | 14/17 | 10 层 `sealed pos=4096 rK=rV=128 obs=16` |
| 4096 | `all4` | v2 0.15529 / max 1.56481 | **0.06210 / max 0.24341** | 14/17 | −60.0% / **−84.4%** |

- v3 的 `all4` 在 512 上均值 0.03922 **低于** `turbo4k3v` 本体 0.04169，属该样本集内的误差
  抵消；4096 上 `all4` 仍是 0.06210 > 0.03111，因此**不据此把四功能升为默认**。
- BFLA 的 delta 是**同 codec 稠密对照**（不是相对 `none`）；`kept` 41–72%，`protected_tail=0`
  后尾部行也真正稀疏，因果正确但仍是近似。
- **流式切分对照**（`p2592` 单发 vs `p2560+32` 两段）：稠密本身在第 2 个 token 就因 GEMM
  `N=544` vs `N=32` 的归约顺序分叉；`HERD_BFLA=1` 的切分输出与单发在前 3 个 token 一致
  ⇒ 该分叉属稠密批量归约，**不是** BFLA 未来 query 泄漏。

512-token × 511 间隔单流（`--max-context 262144 --batch 2 --kv q8_0`，2 轮）：
`none` 78.45/78.15 tok/s，`turbo4k3v` 87.59/87.54（**+11.7%~+12.0%**），
`saw4k4v` 79.56/79.87（≈噪声，first8 与 none 逐位相同，uniq 143 无周期塌缩）。
双流仅 2 轮、噪声大，不作正式验收；`turbo4k3v` 的单流 +11.8% 是真实产品收益。

真实 `strata-poly` 4 平面持久化烟测（单槽 `--batch 0`，512-token，66.6 s）：`saw4k4v`
SAVE→RESTORE round-trip `reused=511`、`first8` 逐位相同；跨布局（`turbo4k3v` 读 SAW 文件）
与 1 字节篡改均被 `SERR invalid` fail-closed 拒绝、零脏载。

**四功能同进程全开烟测**（`HERD_MODULES=turboquant-kv,leapquant-v3 HERD_TQ_KV=saw4k4v
HERD_BFLA=1 HERD_HACHI=1 HERD_LEAP=1`，4608-token，`--max-context 16384 --batch 0`，
`HERD_SEAM_TRACE=1`）：READY 13.8 s、GEN 16 in 12.87 s、`rc=0`、**15 seams（v3 轮）**，单进程内四路同时实证命中——
`[herd-bfla] sparse hit kept=1983/4543 (43.6%)`、`[herd-hachi]` 10 层 seal + decode hit、`[herd-leapquant]`
30 层 GDN hit。独立 HachiWare（512-token 10 层 seal + decode hit）与独立 LeapQuant
（`SAVE` + `leap→none RESTORE reused=511` 跨模式）亦分别实测通过。

## V4 真机实测：真实物理 VRAM 回收（RX 6800，sysfs `mem_info_vram_used` + engine `vram_free_mib`）

> 这是把「净 VRAM 节省 = 0」变成真实可测的验证。全部零改上游、`--kv q8_0`、
> `--vram-reserve-mib 512 --expert-gpu-reserve-mib 0`（10240/10240 专家全驻留）。

**实验 A：LeapQuant V5 Compact Stride 启动省显存**（`--max-context 262144 --batch 2`，GEN 4）

| 臂 | READY (`mem_info_vram_used`, free) | GEN4 后 free |
|---|---|---|
| `none` | 15437.30 MiB（930 MiB） | 909 MiB |
| `leapquant-v3`（LQV5 41,024 B） | 15303.25 MiB（**1064 MiB**） | **981 MiB** |
| **差值** | **+134.04 MiB 真实物理省** | **+71.86 MiB 净空闲** |

**实验 B：16K 真实 prompt 活动显存 + VMM hole-punch**（`--max-context 32768 --batch 0`，16,384 真实 token，GEN 8）

| 臂 | READY | LIVE_16K（free） | 相对 none |
|---|---|---|---|
| `none`（Q8） | 15616.99 | 15638.43 MiB（729 MiB） | — |
| `saw4k4v`（v2 528 B） | 15442.25 | 15463.67 MiB（904 MiB） | −174.76 MiB |
| `saw + HACHI VMM` | 15281.95 | 15405.38 MiB（962 MiB） | **−233.05 MiB**（较 saw 再 −58.29） |
| **`all4`（17 seams）** | 15191.89 | 15383.53 MiB（984 MiB） | **−254.90 MiB**（READY −425.10，较 saw −80.14） |

- **10 层 VMM hole-punch 实证**：`all4` 在 `pos=16384` 一次性封存 10/10 层（`rK=80 rV=96 eb=8096/16192
  obs=16 cached=1`），每层 `punched=8,388,608 B (80.00 MiB 总) - hachi=5,365,888 B (51.17 MiB 总)`
  ⇒ **净 KV +28.83 MiB**（每层 +3,022,720 B），且 `hipMemGetInfo` 实时上升、HIP Graph 恢复回放正常。

**实验 C：V4 快速 512 / 4096 质量烟测**（17 样本，参考 `none` Q8）

| 上下文 | 臂 | mean_KL | max_KL | top-1 |
|---|---|---:|---:|---:|
| 512 | `leap_v5_compact` | **0.00870** | 0.06215 | 16/17 |
| 512 | `saw_hachi_v4` | 0.02851 | 0.09149 | 15/17 |
| 512 | `all4_v4` | 0.02193 | 0.07366 | 16/17 |
| 4096 | `leap_v5_compact` | **0.00497** | 0.06124 | 16/17 |
| 4096 | `saw_hachi_v4` | 0.04167 | 0.40442 | 16/17 |
| 4096 | `all4_v4` | 0.12891 | 1.18603 | 15/17 |

- `leap_v5` 在 512/4096 都最温和（0.00870 / 0.00497）；`all4` 4K 偏高（0.12891，opt-in），
  与 v3 的 0.06210 不同（本轮 prompt 集/量化改动后重测值，均如实记录、不挑好看）。

**实验 D：安全与持久化烟测（全 PASS）**
- `--batch 2` 四功能全开 `BGEN`：`rc=0`、2/2 `BDONE`（无崩溃）。
- LeapQuant 压缩态 `SAVE 90,313,204 B` → `RESTORE reused=511/512 (99.8%)` `first8` 逐位一致；
  `none` 跨布局 `SERR invalid` 拒收。
- HachiWare 打洞后 `SAVE`：10 层 80 MiB VMM punch 后 `SAVE` 被 `SERR io ... save_card_rows refused
  on VMM-punched HachiWare KV cache` **fail-closed 拒绝，零 GPU fault**。

## V5 论文精修 + 图安全 VMM 真机实测（RX 6800，默认 --graphs ON）

最终产物（`cmake --preset wip-sage`）：
- `build/wip-sage/upstream/strata-poly`：md5 `c6a31e15e0a2180b21b275367a9eb3f0`
- `build/wip-sage/features/turboquant-kv/herd-sage-logits`：md5 `2bd43b6aa8992c1b37eb53db762332b5`
- 8/8 个触及 L2 TU（`saw4.hip` / `bfla_prefill.hip` / `hachi_attention.hip` / `vmm_kv_plane.hip` /
  `turboquant-kv/src/seams.cpp` / `attention_overhaul.hip` / `gdn_leap.hip` / `leapquant-v3/src/seams.cpp`）
  在 `-Wall -Wextra` 下 0 条可执行告警；7/7 GPU 单元测试 PASS；`tools/bench_modules_test.py` 8/8；
  `bash tools/delivery_smoke.sh` PASS；`tools/verify_modules.py` 14/18（0 新增失败）；
  seam 计数 `0/11/12/14/14/4/18`；7/7 非法配置 SIGABRT (exit 134)；
  `git -C third_party/upstream status --porcelain` 为空；RX 6800 空闲显存 `101,982,208 B`。

主线精修：
- **HachiWare V5.1/V5.2**：列中心化 + 白化 INT8 SCB（`B/col_scale^2`，+2048 B/层），Pre-RoPE 64-dim K SVD +
  混合 decode（rank-256 `max_err = 0.000383 / 0.000391`，rank-64 `= 0.001782 / 0.002240`），严格因果 EB
  （`sum_w max_{h in GQA}` + 5-tap AvgPool1d），无量纲相对遗憾 `auto_route`，`can_safely_punch` 门控，
  无损 sink/recent `unseal_layer`，`Qwen35::head_key` 第 14 条 seam（`orig*2+sealed` 图键分离 + O(1) 2 MiB 前沿护卫）。
  V5.2 零稀释 `seal_layer` 加速（60→40 次 eigensolve，列主 AVX + 4 核 `std::thread` 并行，30→20 tiled EB 与
  CPU eigensolve 重叠，单一 RAII 瞬态 GPU workspace、永久 VRAM 0 B，精确 rank-256 trace/whitening）：
  4K `all4` `24.21s -> 6.02s`（4.02×，10 层 seal 开销 `21.13s -> 2.95s`）；
  8K `all4` `29.67s -> 10.57s`（2.81×）；
  16K `all4`（默认 `--graphs ON`，10/10 `pre_rope=1` 80 MiB punch）`132.45s -> 45.21s -> 24.86s`（5.33× 总提速）。
- **BFLA V5.1/V5.2**：`kBlockSize=64`，`kQueryAlign=16`，默认 `protected_tail=128`，严格因果 past-4 query window +
  Eq.8 logsumexp，Eq.9-10 Ratio-K mandatory-inside budget，对数 softmax 无下溢排序 + `kv_head`-interleaved
  top-1 anti-starvation，几何 `d_scores` 增长与预计算 sort keys。V5.2 `score_means` wave32 1-pass：
  `531.66 ms -> 14.83 ms`（35.85× GPU 加速；8K `saw+bfla` `9.47s -> 7.25s`，
  8K `saw+bfla+leap` `49.71s -> 7.38s` = 6.74×，Leap 只加 0.13s）。
- **SAW v2.1**：第 4 Max-1960 Gaussian RMS 候选 `0.3356*rms`（wins=324，`gauss 19.36 dB / spiked 20.06 dB`，
  128-lane 并行 tree reduction，8K prefill `4.72 s` 较 `none` `4.90 s` 快 +3.8%）。
- **LeapQuant V5.2**：`gdn_block` 只读 proof 后删除冗余重压缩，max-norm-row rank-4 init（`anisotropic 5.49e-8`），
  安全分块 FP32 prefill（`n>=max(W,16) && !rows_of_ && snap_bits_==0 && !recording_ && !capturing`，
  `HERD_LEAP_PREFILL_COMPACT=1` opt-out）+ 流感知 graph-pinned 2 MiB scratch
  （16K `all4` prefill `132.45s -> 49.88s`，2.65×；8K `saw+bfla+leap` `49.71s -> 31.28s`，1.59×）。

实测 KL（同 `ref_512.bin` / `ref_4096.bin`，17 样本 teacher-forced）：
- 512-tok（18 行）：`saw_v21` `0.01851`（扣 row 6 后 `0.01578`，18/18）、`leap_v52` `0.00401`
  （max `0.00833`，18/18）、`saw_hachi_v51` （V5.1 `0.02473` 15/18；V5.2 `mean=0.02742`，
  `excl6=0.02370`，top-1 `16/18`）、`all4_v52` （V5.1 `mean=0.02070` max `0.05880` 16/18；
  V5.2 `mean=0.02109`，`excl6=0.01907`，`max=0.05675`，`top-1=18/18`（扣后 `17/17`））。
- 4096-tok（18 行 / 扣 row 6 后 17 行）：`saw_v21` `0.30650` / `0.02365`（17/18）、`leap_v52`
  `0.28040` / `0.01579`（18/18）、`saw+bfla_v51(t=128)` `0.21758` / `0.02591`（17/18，扣后 17/17）、
  `saw+bfla_v51(t=0)` `0.06364` / `0.02817`（17/18）、`saw_hachi_v51`（V5.1 `0.24060` / `0.03990`
  16/18；V5.2 `18-row=0.24309`，`excl6=0.04270`，扣后 top-1 `17/17`）、`all4_v52`
  （V5.1 `0.25183` / `0.05026` 17/18；V5.2 `18-row=0.26623`，`excl6=0.04264`，
  扣后 top-1 `17/17`，18 行 `17/18`，较 V4 `0.12891` 降 66.9%，较 V5.0 `0.03317` 仍回落）。

16K LIVE 默认 `--graphs ON` 物理 VRAM、速度与引擎级 rewind 证明：
- `all4_v52` READY `15,191.9 MiB`（较 `none` `15,616.99` 省 425），LIVE `15,359.8 MiB`
  （较 `none` `15,638.4` 省 281），10/10 层 `pre_rope=1` punched `80.00 MiB`
  （`net KV +28.79 MiB`），prefill `132.45s -> 45.21s -> 24.86s`（5.33× 总提速）。
- 引擎级 rewind（80 MiB punch 后，同 `b4094816` 序列）：
  `pos=28<=64` 精确 sink rewind `[63,220,97247,132817]` 与未打孔对照逐位一致；
  `pos=0` `[1710,271,248068,198]` 与新会话逐位一致；
  `pos=496` 中段 rewind `SIGABRT` fail-closed（`[herd-hachi] fatal`）；
  4K+`GEN 4300` 默认 `--graphs ON` 零 page fault；
  `SAVE` after punch `SERR io`（fail-closed）；
  短 8-tok prompt + `--batch 2` `2/2 BDONE` 零崩溃。

诚实开放项：生产默认不变（`HERD_MODULES=turboquant-kv`、`HERD_TQ_KV=turbo4k3v`，BFLA/Hachi/Leap 仍 opt-in）；
4K `all4_v52` 扣 row 6 后 `0.04264` 仍高于严格 `≤0.01` 质量门槛（较 V4 `0.12891` 降 66.9%，较 V5.0 `0.03317` 仍回落）；
16K `all4_v52` prefill `24.86s` 仍为原生 `none`（`11.53s`）的 2.16×，未达生产速度。

## 接手后怎么干

- **先把功能接到真实入口，再调优。** 有净收益希望的路径遇到安全接入缺口，
  要修并验证，不拿它当 defer。实测慢、净收益不明或预期收益小的才暂缓，
  并写清重开条件。不把隔离演示、参数开关或实验镜像报成已交付。
- **优先观察，其次微基准，全量兜底。** 先读现有源码和产物，用覆盖矩阵
  合并能共享载模、输入和对照的实验，专门纳入高风险交互。共享只读证据，
  隔离可写状态；失败只补能区分原因的对照，不为整齐重跑。
- **完成信号就是开工信号。** 并行切出若干条真正影响交付的步骤；跑机器时
  做静态审查、反例、数学证明和证据查缺。完成立即接下一步，整点只兜底；
  不频繁轮询，不让其他工作排队等同一张卡。
- **精度不堵开发，错误不能交付。** 数值近似按事前约定报告；错误状态、
  丢行、越界、因果泄漏、失效回退或未退休的缓冲复用要修或禁用。

## 这轮的教训

1. **先定交付判据。** 做过许多私有观测却没有普通引擎 ON/OFF，是偏向
   演示的根因。下一次先定正常入口、状态所有者、回退点和通过判据，
   再做足以消除关键未知的验证。
2. **用现用服务作商业和性能基线。** SAW 的 816 B 只是诊断配置，不能
   代替原版 520 B；同样不能用原生 Q8 的 1,088 B 冒称比现用的 464 B
   更省。用户选原版是为了质量，需与现用配置同口径验证换来的质量。
3. **冷启动和局部节省都不能报成提速。** BFLA 平衡预热实测缺块版
   729 µs 对原生 317 µs；SAW 两核版也六组全输。先查是否真正去掉原生
   工作，把分配、拷贝和退役计进去，再决定投入。
4. **对照必须有相同的运行语义。** LeapQuant 的 19+1 与旧 57 行批处理
   会走不同算子；正确候选与同次同分段对照逐字节一致。设备测试前，
   也要用实际启动身份和入口验证文件描述符、参数、工作目录和模型身份。
5. **“接入”不等于“值得默认”，但默认必须随实测证据更新。** v1 时 SAW（H16/G256，520 B）
   质量与显存两轴都不如 `turbo4k3v`；v2（528 B，128 点对称 WHT + 每头两个 scale + MSE 裁剪）
   在同口径下 mean KL 反超 24–33%（512：0.02791 vs 0.04169；4K：0.02365 vs 0.03111），
   说明当初的 1.9–2.0× **是 H16/G256 的量化瓶颈，不是 4-bit 的天花板**。但默认仍是
   `turbo4k3v`：528 B > 464 B，且满口径吞吐与 262k 满载未测。集成完成、质量达标、
   默认启用是三个独立决策，各自要自己的证据。
6. **长 prefill 的派发病态点仍真实存在。** `--max-context 262144` 下 `chunk_=4`，16K/32K
   长 prefill 会被 dispatch 拖慢（记录在案）；BFLA 在长上下文的真实加速比需在 `chunk_` 正常
   的 32K 档单独实测，不能用 262144 档的慢样本外推。
7. **零冲突 seam 是四功能共存的前提。** 四功能只靠 **单一 KV owner + 单一 GDN owner、17/18 条互斥 seam**
   共存（Hachi 关/开：13/14 在 `turboquant-kv`、4 在 `leapquant-v3`），共享的 `copy_seq` 只作失效通知而不各装一套。
   **v4 起「原位压缩换的是带宽、不是显存」这条已被打破**：HachiWare 用 INT8 SCB + compact EB +
   L2 `VmmKvPlane` 的 2 MiB VMM hole-punch 把已封存中段 KV 物理返还驱动；LeapQuant 用
   `Qwen35::recurrent_floats()` 压缩步长让 30 层 GDN 状态按更小 stride 分配。真机实测
   `--batch 2` 省 134 MiB、16K `all4` 省 255 MiB（详见上方 V4 真机实测）。
8. **ROCm 7.17 / clang 24 在 gfx1030 上会错编嵌套的非内联 `__device__` 函数。** LeapQuant V4
   曾出现「零输入 40 步测试在第 0 步就产出 NaN」；二分 `-O1` / `-O2` / `-O3
   -fno-strict-aliasing` 与 LLVM IR 定位到：`leap_gdn_state_head_body` → `commit_window_head_inplace`
   这类带 `__shared__` 与 960 B 私有栈帧的嵌套 `internal fastcc` 调用在 `-O2/-O3` 下被错编，
   仅 lane 0 写出。修法是 `__device__ __forceinline__`，不是降优化级。**新 HIP 核若出现
   莫名其妙的单 lane 结果或 NaN，先怀疑这条，再怀疑算法。**
9. **ROCm 7.17 / KFD 的物理 BO 最小粒度是 2 MiB，即使 `hipMemGetAllocationGranularity(MINIMUM)`
   报 4 KiB。** 用 `hipMemCreate(64 KiB)` 实际会物理分配 2 MiB BO（32× 膨胀），VMM 单元测试的
   `hipMemGetInfo` 实测抓到了这一点。修法：`VmmKvPlane` 改用 `gran_recommended`（2 MiB）分配、
   把 8–32 B 的极小 scale 平面退回轻量上游 `e->kv_alloc()`，再把精确 sink+recent（~101 KiB/层）
   拷进自包含 `d_exact_*`，于是 `[0, seal_end)` 全死、`punch_hole(0, seal_end)` 从 chunk 0 起整块
   释放且零 BO 膨胀。**做任何 VMM 粒度假设前，先实测 `hipMemGetInfo` 实际变化量。**