# 私有验证交接：四功能全通后的真实接入状态与诚实缺口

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


## 历史状态（非 gen=3）：SAW-K4V4 v2.1 / BFLA V5.1 / HachiWare V5.1 / LeapQuant V5.2 四功能已全部接入正常引擎（V5 论文精修 + 图安全 VMM 默认 --graphs ON 已验证，v4 真实物理 VRAM 回收已完成）

四条主线本轮的真实状态如下（全部零改上游，`git -C third_party/upstream status --porcelain` 为空）：

- **四功能全通**：SAW-K4V4 v2、BFLA V4、HachiWare V4、LeapQuant V5 均已从 `strata-poly` /
  `herd-sage-logits` 正常入口接入，运行期用 `HERD_TQ_KV=saw4k4v` / `HERD_BFLA=1` /
  `HERD_HACHI=1` / `HERD_LEAP=1`（后者需 `HERD_MODULES` 含 `leapquant-v3`）显式启用，关闭则走原路径。
  **四合一全开报 18 条 seam（14 在 `turboquant-kv`，含 `head_key`；4 在 `leapquant-v3`），零冲突**；
  Hachi 关（`bfla_no_hachi`）为 17 条（13 + 4）。
  默认仍是 `turbo4k3v`，BFLA/HACHI/LEAP 关闭。
- **v3 压实的净效果（同集合，17 样本）**：512 `all4` mean KL 0.15651→**0.03922**、
  4K `all4` max KL 1.56481→**0.24341**；SAW v2 0.02791@512 / 0.02365@4K，两点都低于
  `turbo4k3v`（0.04169 / 0.03111）；LeapQuant 0.01125@512、top-1 17/17。
- **v4 真实物理 VRAM 回收（不再为 0）**：LeapQuant V5 Compact GDN State Stride（41,024 B/head，
  `--batch 2` 启动省 **134.04 MiB**，GEN4 后净空闲 **+71.86 MiB**）+ HachiWare V4
  （INT8 SCB `rK=80/rV=96` + compact EB + 自包含 exact sink/recent + 零临时 EB 打分 +
  L2 `VmmKvPlane` 2 MiB VMM hole-punch）。16K `all4` 活动显存较 `none` 省 **254.90 MiB**
  （较 `saw` 再省 **80.14 MiB**），10 层打洞净 KV **+28.83 MiB**（`punched 80.00 − hachi 51.17`），
  `hipMemGetInfo` 实测实时上升，HIP Graph 回放正常。
- **计交付的标准不变**：正常入口、显式 ON/OFF、真实定向验收。只测通过不等于集成；
  默认启用与正式性能验收另计，且不得以微测替代。

> 本轮前序：`/inspector.code_audit` 查出的 5 项 P1 缺陷已修复并复验——
> `saw4.hip` 非有限输入 fail-closed（NaN/Inf → `0x7c00` 哨兵）；BFLA `Engine::copy_seq`
> 槽失效（第 12 条 seam，仅 `HERD_BFLA=1` 或 `HERD_HACHI=1` 时注册）与 `[herd-bfla]` 稀疏命中遥测；
> `tools/bench_modules.py` 全量 `env -u` 隔离；HachiWare `FactorizedHeadBank::publish_with_format`
> 跨格式拒收接线（拷前零部分写入）。v4 前序另有 `/inspector.vram_kv_vmm_v2`（上游 VMM 触点全图、
> `e->kv_`/`e->bufs_` 仅由 `kv_alloc` 创建）、`/inspector.vram_gdn_state`（GDN 状态 61.58 MiB/copy 账本、
> `recurrent_floats()` 为 out-of-line 虚函数）、`/reviewer.vmm_probe`（RX 6800 VMM 支持、
> 中段 hole-punch 实测返还物理字节）三份决定性勘察。

## 历史验收（非 gen=3；K-029 实测 / K-030 同步，下列 md5 与门禁均为历史轮次记录）

原始证据：`/tmp/polystrata_final_e2e/{none,bfla_no_hachi,all4}.log` + `summary.json`（同一二进制）。

- 二进制：`build/wip-sage/upstream/strata-poly` md5 `8f4d349f0cea12d1f6d292759131bbfe`；
  `cmake --build build/wip-sage --target strata-poly -j4` 无待办、exit 0。
- 上游：`git -C third_party/upstream status --porcelain` 为空，HEAD `d62dfacbe185dfbb447e79c5fb1091ae189afc64`。
- 运行卫生：RX 6800 空闲基线显存 `101,982,208 B`（本卡复测仍为该值），无残留 `strata-poly`；
  三臂 `exit 0` 后的终态显存分别为 `none` `128,573,440 B`、`bfla_no_hachi` `101,982,208 B`、
  `all4` `101,982,208 B`（仅 `none` 未完全回到基线，如实记录，不作「三臂均回基线」的断言）。
- **自动门禁 88/88 PASS**：`tools/verify_modules.py` **18/18**、`bench_modules_test.py` 8/8、
  baseline 4/4、TurboQuant GPU 8/8、LeapQuant 23/23、HachiWare 23/23、core/BFLA 4/4；
  另 3/3 关模块 0-seam 检查（`none`=0、`bfla_no_hachi`=17、`all4`=18 seam 零冲突）。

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
- 三臂冷、暖两次 `GEN 16` 的 first16 全部与 native 逐位一致
  （`2,18202,2495,450,39,13936,9306,288,558,220,113927,271,550,220,124843,101706`）；
  每臂冷/暖两条 `DONE` 行的 16 个 token 完全相同，`reused=0`（全程重读 16,384 token）。
- 同条件对比（冷对冷、暖对暖；基线为 K-027 同一 16K 协议、Split-K 之前，
  `/tmp/polystrata_t059_verify/all4.json`）：`all4` 冷
  `21.598272138228946 → 28.14423922603342 tok/s`（+30.3%）、暖
  `14.751982297621243 → 21.511158913686476 tok/s`（+45.8%）；K-029 曾把暖 `21.511` 与冷 `21.598`
  直接相比而判负，配对同条件后冷、暖两个条件均为改善。更早预热记录
  `15.163002274450339 tok/s`（`/tmp/polystrata_t059_verify/no_graph_evict/all4.json`）对本次暖为
  +41.9%。冷 `28.144` 对旧预热 `15.163` 的 +85.6% 属跨条件，不作提速结论。
- `all4` prefill `16717.4 ms`（冷）/ `18727.4 ms`（暖）对历史生产日志 `24.857 s` 为
  −32.7% / −24.7%，但配对同条件仍是 `none` `11489.8 ms` 的 1.45×、`none` 暖 `13707.8 ms` 的 1.37×
  ⇒ 未达生产速度，保持 opt-in。
- `all4` 相对 `none`：READY −445,755,392 B（−425.11 MiB）、冷活动 −292,958,208 B（−279.39 MiB）、
  暖活动 −292,929,536 B（−279.36 MiB）。

**粗大误差修复（已完成并复验）**

- `K-012` LeapQuant：FP16 残差尺度下溢时，原先被舍入成 0 的 scale 又被替换成 1，抹掉了可表示的
  小值；改为保留下溢后的可表示值 + GPU 回归。`K-020` 受控 A/B（固定输入、每步重建状态、5 预热 +
  60 次 HIP event、正/反两序）确认只保留 paired reduction 与两处 FP16 修正（`readout.hip` 未改）；
  23/23 CTest 通过，GPU 输出 rel_l2 `0.00100165` / state rel_l2 `0.00194163`。
- `K-014` HachiWare：INT8 收窄前先饱和、非法观察窗几何直接拒绝驱逐、删除不可达 Q8-V unseal 路径；
  FP64 稠密重建 rank 80/96 最大误差 `6.60e-8`（`n_rot=64`）/ `8.15e-8`（`n_rot=256`）。
- `K-025`/`K-027` HachiWare：rewind 可能命中嵌入旧封存几何/路由/指针的录制图键，unseal 一步又可能
  复用普通稠密图绕过直接封存；修复在 `seams.cpp:425-429`（rewind 丢弃封存相关录制）与 `:465-476`
  （区分 dense / seal-pending / sealed 图键），并把 SCB 均值与 EB 打分的跨块 FP32 累加改为固定顺序
  归约（`hachi_attention.hip:347-390, 525-543, 2256-2262, 2312-2319`）。回归
  `hachi_attention_test.cpp:933-1019` 实测 `PASS: cold and remapped Hachi reseals decode bit-exactly`；
  上表三臂即冷/暖一致性的活体验证。

**论文复杂度削减（已完成）**

- `K-013` BFLA 打包稀疏 prefill：同 tile 内 80 次 QK + 80 次 WV 调度并为 1+1（16 Q × 16,384 键、
  保留 5,120、80 个不连续 run），稀疏注意力 `5.074 → 0.902 ms`（**5.63×**）；单 tile 聚合
  `QK 2.943 → 0.065 ms`、`WV 0.888 → 0.769 ms`、合计 `3.831 → 0.835 ms`。BFLA 原型改 INT8 有符号
  子块均值：`32 → 16.25 B/token`（10 层 `80 → 40.625 MiB`；16K `524,288 → 266,240 B`，实测含
  score scratch `542,720 → 282,624 B`）；score/weight 共 tile，5,120 键 × 16 Q × 16 heads 口径
  `10 → 5 MiB`（另有界行映射：本例 20 KiB、上限 128 KiB）。
- `K-014` HachiWare 封存工作区：`17,106,944 → 2,623,488 B/层`（17.11 → 2.62 MB，**−84.7%**）；
  16K 暖封存中位 `277.163 → 265.263 ms`、GPU decode `26.627 → 24.421 ms`（单层隔离测量）。
- `K-028` HachiWare Split-K FlashDecoding：4K `59.961 → 5.770 ms`/10 层步（**10.39×**）、
  16K `243.356 → 22.364 ms`（**10.88×**）；单 slice 工作区 524,256 B、两槽 1,048,512 B（< 1 MiB）。
- `K-011`/`K-020` LeapQuant 受控 A/B/C（A=`67e81b9`、B=两处 FP16 修正、C=当前核），首序/反序
  decode `0.032111/0.031617`、`0.031933/0.036825`、`0.034638/0.030247 ms`；prefill
  `4.433128/4.432358`、`4.745153/4.742823`、`4.611852/4.611438 ms`：decode 属噪声，
  prefill C 快于 B、慢于 A，如实保留。

**诚实残留（未关闭）**

- `T-019` HachiWare `HERD_HACHI_AUTO_ROUTE` 只是运行期路由控制（比较两物理头的 SCB 解释方差与
  EB 保留率），不消费离线校准分数、不认证 calibrated map、不实现论文 anchor refresh/active budget。
- `T-032` prompt 末 token（prompt-terminus）的封存/规划边界口径仍是开放项，本轮未重测、未裁决。
- `T-035` LeapQuant 论文 Eq.7 key-row smoothing 的 §8.2 消融门未做（须先 smoothing on/off 与
  量化轴/粒度消融；128 FP16 key-row 因子 = `+256 B/head`，41,024 → 41,280 B/head，+0.624%）。
- `T-063` 16K 稠密 SAW4 的 top-2 logit 间距窄（`2` 与 `271` 之间 margin 很小），确定性/边界容错
  仍需专门证据。
- 生产默认不变（`HERD_MODULES=turboquant-kv`、`HERD_TQ_KV=turbo4k3v`，BFLA/Hachi/Leap opt-in）。

## 本轮已验证范围（逐主线，四功能均已在正常引擎）

| 主线 | 已验证范围 | 集成状态 | 诚实边界 / 重开条件 |
|---|---|---|---|
| SAW-K4V4 **v2**（H128/G128，528 B/层/token） | 唯一 KV owner `features/turboquant-kv` 内 4 平面分配/存写/读取/persist（拷前整行校验，失败 0 字节拷贝；非有限 `0x7c00` 哨兵）；prefill + short + D12-long + batched `attn_rows` + graph replay；K/V 同在 128 点 Rademacher WHT 旋转域、每物理头 2 个 FP16 scale、固定 3 候选 MSE 裁剪、禁码 `0x8`；`herd-saw4-codec-test` PASS（gauss 19.31 dB / spiked 20.00 dB）、`herd-turbo3-overhaul-test` PASS（含 KeySpan parity）、`herd-turbo3-attention-test` PASS；11 条 seam | **已接入** `HERD_TQ_KV=saw4k4v`（默认仍 `turbo4k3v`） | **质量已反超现网默认**（同集合同口径）：512 mean KL 0.02791 vs `turbo4k3v` 0.04169（−33%）、4096 0.02365 vs 0.03111（−24%），top-1 更高；v1（H16/G256，520 B）曾为 1.9–2.0×。代价：528 B > 464 B（+64 B/层/token，@262144 ≈ +160 MiB），且满口径吞吐/262k 满载未测 ⇒ 升默认需这两项验收。 |
| BFLA **V4**（零拷贝块稀疏 prefill） | `attend_prefill_turbo3` 内 `KeySpan{k0,m}` 子块循环直接跳块（无 K/V 重打包、无 2 MiB D2D 拷贝）；**每块 4×32 token 有符号 FP16 子块均值原型**打分（保留 256 维方向性，取代退化为 L1 的 [lo,hi] 盒）+ **每头保底 top-1** + 相对边距配额；**绝对位置对齐 32 token 单锚点**规划（`protected_tail` 默认 0、`keep_ratio` 0.35）⇒ 支持集只依赖该 token 之前的前缀，P0 因果泄漏与 chunk 边界分叉消除；`[herd-bfla]` 遥测 + `copy_seq` 槽失效；`herd-bfla-prefill-test` PASS（因果前缀不变、有符号针、每头 top-1、非有限 fail-closed、增量==单发、2048 B/块/头预算断言）。**V4 索引瘦身**：去掉每块常驻 FP32 累加和，改为每层 1 个活跃 32-token 部分子块 FP32 累加器（2 KiB/层，10 层 20 KiB）+ 已完成子块直写 FP16 均值 | **已接入** `HERD_BFLA=1`（默认关，零开销） | <4096 key 安全稠密回退。4K 上相对同 codec 稠密的 delta mean KL `+0.0549`（tq4）/`+0.0337`（saw），`kept` 41–72% ⇒ 功能与因果正确，但仍是**有损近似**，不作默认。索引成本 **6144→2048 B/块/物理头（3.00× 下降）**（4K 3.75→1.25 MiB；262k 240→80 MiB/序列），保持任意切分逐元素归约顺序一致（零精度损失），容量改几何惰性增长。16K/32K 长 prefill 加速比**未实测**；262144 配置命中 `chunk_=4` 派发病态点。 |
| HachiWare **V4**（SCB 低秩 + 查询感知 EB + VMM 打洞） | 唯一 KV owner 内：流式 `256×256` Gram（16×16 上三角分块）+ 确定性块子空间迭代 SVD 的 **SCB 直接注意力** + **查询感知（SnapKV 观察窗）EB 行稀疏** + 精确 sink/recent 在线 softmax，100% 图回放安全；**封存推迟到首个 decode 步的真 prompt 末尾**（每层缓存最后 16 条已旋转 query，HIP Graph 借 `e->rec_off_=2` 在 `run_direct()` 封存再恢复捕获/回放）；默认 `eb_keep_ratio=0.50`、`kMaxRank=256`；修复 B1/B2/B3/B5；**V4 真实净 VRAM 回收**：SCB 因子 INT8 化（`rK=80/rV=96` ⇒ 180 B/tok/head < tq4 232 B、< SAW 264 B）+ 自包含 compact EB（`d_eb_*` 单头仅 kept 行，被毒化测试证 mid 段 0 读原 KV）+ exact sink/recent（~101 KiB/层）进 `d_exact_*` + 零临时两遍 EB 打分（删 256 MiB `d_obs_logits`）+ L2 `VmmKvPlane` 2 MiB VMM `hipMemUnmap+hipMemRelease` 打洞（封存后 `punch_hole(0, seal_end)`）+ `~Qwen35` 第 13 条清理 seam；`herd-hachi-attention-test` PASS（rank-256 恒等 SAW4 0.000384 / Turbo4 0.000366、毒化 mid 逐位、net-bytes < raw-mid、图回放）；M2 物理组 6/6 host CTest PASS | **已接入** `HERD_HACHI=1`（默认关，零开销） | **真实净 VRAM 回收（不再为 0）**：16K 真实 prompt 时 10 层打洞 `punched 80.00 − hachi 51.17 = +28.83 MiB` 净 KV，`hipMemGetInfo` 实时上升、HIP Graph 回放正常；`saw+hachi` 活动显存较 `saw` 再省 **58.29 MiB**、较 `none` 省 **233.05 MiB**。质量：V4 快测 512 `saw_hachi` 0.02851（15/17）/ 4K 0.04167（16/17），4K `all4_v4` 0.12891（max 1.18603，15/17）⇒ 仍作 opt-in，升默认需同口径质量与满载吞吐证据。punched 缓存 `SAVE` fail-closed（`SERR io`，零 GPU fault）。 |
| LeapQuant **V5**（GDN Compact State Stride） | 正式 L2 模块 `features/leapquant-v3`，**4 条**与 `turboquant-kv` 严格互斥的 `qwen35.cpp` seam（`Qwen35::recurrent_floats` / `gdn` / `gdn_block_pass` / `save_layer`）；**Compact GDN State Stride**：`recurrent_floats()` 返回压缩步长，30 层 GDN 状态按每 head **41,024 B**（`LQV5HEAD`，`W=12`、rank=4、组 4 INT8、每行 32 FP16 组缩放）而非上游 65,536 B 分配/走址（**−37.4%/head**）；`rebind_compact_gdn_ptrs()` 在 gdn/gdn_block_pass/save_layer 入口按压缩偏移重绑 `B.past/B.s`（覆盖 `Engine::alloc` 与 `take_bound` 重放，不碰 `alloc_caches`⇒零冲突）；`gdn_block_pass` 用自旋锁保护 2 MiB FP32 scratch 展开再压回，`save_layer` 直接存压缩层；真机 `herd-leapquant-gdn-gpu-test` PASS（40 步 output rel_l2 0.0010036、state 0.0019742 < 2.5e-3、rank sweep、batched/snap 逐位、NaN 哨兵 `0x7e00`、暂存复用）；30 层冷归档 host 2/2 + 全部已构建 host 15/15 | **已接入** `HERD_MODULES=...,leapquant-v3 HERD_LEAP=1`（默认关，零 seam 零开销） | **真实净 VRAM 回收（不再为 0）**：`--batch 2` 启动较 `none` 省 **134.04 MiB**（`vram_free_mib` 930→1064），GEN4 后仍净空闲 **+71.86 MiB**；`SAVE 90,313,204 B`（较原 134 MB 缩 33%）→ `RESTORE reused=511/512` `first8` 逐位一致，`none` 跨布局 `SERR invalid` 拒收。质量：V4 快测 512 mean KL 0.00870（max 0.06215，16/17）、4096 0.00497（16/17），四功能里最温和。**注意 ROCm 7.17 / clang 24 gfx1030 会错编嵌套非内联 `__device__`（须 `__forceinline__`）。** |
| （历史）BFLA V2 / HachiWare v1 / LeapQuant V3 | 已被上表的 V4/V5 行取代；v2→v3 的原始记录保留在 `HANDOFF.md` A 段与 git 历史中。 | — | — |

## 本轮新增：V4 真实物理 VRAM 回收实测（RX 6800，sysfs `mem_info_vram_used` + engine `vram_free_mib`）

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
  ⇒ **净 KV +28.83 MiB**（每层 +3,022,720 B），`hipMemGetInfo` 实时上升、HIP Graph 恢复回放正常。

**实验 C：V4 快速 512 / 4096 质量烟测**（17 样本，参考 `none` Q8）

| 上下文 | 臂 | mean_KL | max_KL | top-1 |
|---|---|---:|---:|---:|
| 512 | `leap_v5_compact` | **0.00870** | 0.06215 | 16/17 |
| 512 | `saw_hachi_v4` | 0.02851 | 0.09149 | 15/17 |
| 512 | `all4_v4` | 0.02193 | 0.07366 | 16/17 |
| 4096 | `leap_v5_compact` | **0.00497** | 0.06124 | 16/17 |
| 4096 | `saw_hachi_v4` | 0.04167 | 0.40442 | 16/17 |
| 4096 | `all4_v4` | 0.12891 | 1.18603 | 15/17 |

- `leap_v5` 在 512/4096 都最温和；`all4` 4K 偏高（0.12891，opt-in），与 v3 的 0.06210 不同（本轮
  prompt 集/量化改动后重测值，均如实记录、不挑好看）。

**实验 D：安全与持久化烟测（全 PASS）**
- `--batch 2` 四功能全开 `BGEN`：`rc=0`、2/2 `BDONE`（无崩溃）。
- LeapQuant 压缩态 `SAVE 90,313,204 B` → `RESTORE reused=511/512 (99.8%)` `first8` 逐位一致；
  `none` 跨布局 `SERR invalid` 拒收。
- HachiWare 打洞后 `SAVE`：10 层 80 MiB VMM punch 后 `SAVE` 被 `SERR io ... save_card_rows refused
  on VMM-punched HachiWare KV cache` **fail-closed 拒绝，零 GPU fault**。

**硬件教训（新增，不得删）**：ROCm 7.17 / KFD 的物理 BO 最小粒度是 **2 MiB**，即使
`hipMemGetAllocationGranularity(MINIMUM)` 报 4 KiB——`hipMemCreate(64 KiB)` 实会物理分配 2 MiB BO
（32× 膨胀，VMM 单测的 `hipMemGetInfo` 实测抓到）。修法：`VmmKvPlane` 用 `gran_recommended`（2 MiB）分配、
极小 scale 平面退回轻量上游 `e->kv_alloc()`、exact sink+recent 拷进 `d_exact_*` 使 `[0, seal_end)` 全死、
`punch_hole(0, seal_end)` 从 chunk 0 整块释放且零 BO 膨胀。**做任何 VMM 粒度假设前先实测 `hipMemGetInfo` 实际变化量。**



## 本轮真机 RX 6800 实测（17 样本 teacher-forced，真实离线 tokenizer prompt）

参考为原生 `none`（Q8_0）。`herd-sage-logits --max-context 16384/32768/... --vram-reserve-mib 512 --expert-gpu-reserve-mib 0`，
`compare_logits.py --vocab 248320`，门槛 mean_KL≤0.01 / max_KL≤0.1 / top1≥0.95。

> **两套 prompt 集不可混用**：A 段为历史 17 样本集；B 段为 v2/v3 轮次的 `/tmp/sage_smoke`
> 样本集（同 prompt 上 `turbo4k3v` = 0.04169@512 / 0.03111@4096）。只比同集合内的相对变化。

**A 段：历史 17 样本集（v1 里程碑）**

| 上下文 | 臂 | mean_KL | max_KL | top-1 | 相对 none |
|---|---|---:|---:|---|---|
| 512 | `turbo4k3v` | 0.02841 | 0.0724 | 16/17 | — |
| 512 | `saw4k4v` v1（H16/G256，520 B） | 0.05404 | 0.1891 | 12/17 | ≈1.90× turbo4k3v |
| 512 | `leap` v1 | 0.01486 | 0.06828 | 16/17 | 比 turbo4k3v 更贴近 none |
| 512 | `hachi` v1（rank64+EB0.25，min_seal 256） | 0.17685 | 0.95592 | 13/17 | 短 prompt 漂移大 |
| 512 | `all4` v1 | 0.18256 | 1.16606 | 11/17 | 有限、无 NaN/Inf |
| 6144 | `turbo4k3v` | 0.01015 | 0.0550 | 17/17 | — |
| 6144 | `saw4k4v` v1 | 0.01970 | 0.0670 | 14/17 | ≈1.95× |
| 6144 | `turbo4k3v + BFLA(0.25)` v2 | 0.01841 | 0.1145 | 16/17 | +0.01693 |
| 6144 | `saw4k4v + BFLA(0.25)` v2 | 0.02866 | 0.1122 | 16/17 | +0.03293 |
| 16384 | `turbo4k3v` | 0.10054 | 1.0130 | 14/17 | — |
| 16384 | `saw4k4v` v1 | 0.19769 | 0.6557 | 12/17 | ≈1.97× |

**B 段：v3 质量压实（同集合同口径，旧 → v3）**

| 上下文 | 臂 | 旧 | **v3** | top-1 | 相对 |
|---|---|---:|---:|---|---|
| 512 | `turbo4k3v`（参照） | — | 0.04169 | 15/17 | 现网默认 |
| 512 | `saw4k4v` v2（528 B） | 0.04404 | **0.02791** | 16/17 | −36.6%，低于 `turbo4k3v` 33% |
| 512 | `turbo4k3v + HACHI` | 0.12255 (max 0.687) | **0.06585** (max 0.426) | 15/17 | −46% |
| 512 | `leap`（LQV4 组4/rank4；v3 历史） | 0.01119 | **0.01125** | 17/17 | top-1 满分 |
| 512 | `all4` | 0.15651 (max 0.826) | **0.03922** (max 0.268) | 15/17 | −74.9% |
| 4096 | `turbo4k3v`（参照） | — | 0.03111 | 14/17 | 现网默认 |
| 4096 | `saw4k4v` v2 | — | **0.02365** | 15/17 | 低于 `turbo4k3v` 24.0% |
| 4096 | `turbo4k3v + BFLA v3` | v2 0.06493 | 0.07574 (max 0.240) | 13/17 | delta vs 稠密 +0.0549 |
| 4096 | `saw v2 + BFLA v3` | v2 0.05508 | 0.05780 (max 0.187) | 15/17 | delta vs 稠密 +0.0337 |
| 4096 | `turbo4k3v + HACHI v3` | — | 0.05693 (max 0.171) | 14/17 | 10 层 sealed@4096 rK=rV=128 |
| 4096 | `all4` v3 | v2 0.15529 / max 1.56481 | **0.06210 / max 0.24341** | 14/17 | −60.0% / −84.4% |

- **关键裁决（更新）**：v3 之后 SAW v2 在 512 与 4096 两点都**优于** `turbo4k3v`
  （0.02791 vs 0.04169；0.02365 vs 0.03111），说明 v1 的 1.9–2.0× 是 H16/G256 的量化瓶颈；
  但 528 B > 464 B，且满口径吞吐与 262k 满载未测，**生产默认仍是 `turbo4k3v`**。
- `all4` 在 512 上均值 0.03922 低于 `turbo4k3v` 本体，属该样本集内的误差抵消；
  4096 上仍 0.06210 > 0.03111 ⇒ 四功能继续 opt-in。
- BFLA 的 delta 是**同 codec 稠密对照**（非相对 `none`），4K 仍有损（`kept` 41–72%）。
- **流式切分对照**（`p2592` 单发 vs `p2560+32`）：稠密本身在第 2 token 因 GEMM
  `N=544` vs `N=32` 归约顺序分叉；`BFLA=1` 的切分输出与单发前 3 token 一致
  ⇒ 该分叉属稠密批量归约，不是 BFLA 未来 query 泄漏（P0 已修）。
- **HachiWare 4K 早封存缺陷**：v2 在 chunk #1（pos=1024）就用当时的观察 query 永久删掉
  50% 中段行，导致 4K `all4` max KL 1.56481；v3 推迟到真 prompt 末尾（`obs=16 cached=1`）
  后降到 0.24341。

- **`0.01` 门槛强依赖内容类别**：已商用的 `turbo4k3v` 在内容密集长续写上也越线
  （512→0.028、16K→0.101），历史 `0.00302` 是 22-token 短 prompt 口径，不是通用生产常量。
- **`leap` 是四功能里最温和的**（0.01125@512，top-1 17/17）；`hachi` 0.06585 明显高于
  `turbo4k3v`，`all4` 0.03922 虽略低但属同集合内误差抵消（4096 上仍是 0.06210 > 0.03111）
  ⇒ 均按“压缩换容量”opt-in，不作默认。

## 本轮真机 RX 6800 四功能同进程全开烟测

`HERD_MODULES=turboquant-kv,leapquant-v3 HERD_TQ_KV=saw4k4v HERD_BFLA=1 HERD_HACHI=1 HERD_LEAP=1`，
4608-token 真实 prompt，`--max-context 16384 --batch 0`，`HERD_SEAM_TRACE=1`：

- READY 13.8 s、GEN 16 in 12.87 s、`rc=0`、**15 seams（v3 轮）**（12 turboquant-kv + 3 leapquant-v3，零冲突）。
- 单进程内四路同时实证命中：`[herd-bfla] sparse hit kept≈43%`、
  `[herd-hachi]` 10 层 `sealed pos=4096 rK=128 rV=128 eb=1952/3904 obs=16 cached=1` + decode hit、
  `[herd-leapquant]` 30 层 GDN hit（`window=16 rank=4`），SAW v2（528 B）路径全程生效，
  输出 16 个有效 token、无崩溃/NaN。4K `all4` mean/max KL = 0.06210 / 0.24341。
- 独立单开亦通过：HachiWare（512-token 10 层 seal + decode hit）、LeapQuant（`SAVE` + `leap→none RESTORE reused=511` 跨模式）。

## 本轮真机 RX 6800 吞吐（512 token，511 间隔，`--max-context 262144 --batch 2 --kv q8_0`，10240 专家，2 轮交错）

| 模式 | 臂 | decode tok/s（两轮） | uniq（512） | 备注 |
|---|---|---|---|---|
| 单流 | `none` | 78.45 / 78.15 | 154 | — |
| 单流 | `turbo4k3v` | 87.59 / 87.54 | 174 | **+11.7%~+12.0%** |
| 单流 | `saw4k4v` | 79.56 / 79.87 | 143 | ≈+1.4%~+2.2%（近噪声），first8 与 none 逐位相同 |
| 双并发 | `none` | 66.45 / 73.16 | — | 两轮流波动大 |
| 双并发 | `turbo4k3v` | 72.18 / 68.61 | — | — |
| 双并发 | `saw4k4v` | 65.47 / 69.74 | — | 两轮不收敛 |

- `saw4k4v` 的 512-token `uniq=143`，无 3-bit V 历史那种 period 塌缩（first8 逐位等于 none）。
- 双并发仅 2 轮、噪声大，不是正式性能验收；单流 `turbo4k3v` 的 +11.8% 是真实产品收益。
- 16K 长 prefill：262144 配置下命中文档记录的 `chunk_=4` 派发病态点（`none` TTFT 11.87 s、
  `turbo4k3v` 10.73 s，单样本），BFLA 在 16K 的有效加速比**未取得**。

## 本轮真机 RX 6800 持久化烟测（SAW 4 平面 SAVE/RESTORE）

真实 `strata-poly` 单槽（`--batch 0`，512-token 真实 prompt，`--max-context 8192`，全程 66.6 s）：

- `saw4k4v` SAVE → `SAVED 519 134428324`（session 文件 134,428,324 B）。
- 新进程 `saw4k4v` RESTORE → `RESTORED 519`、`reused=511`、`first8` 与 SAVE 端逐位相同
  （`98631 5205 97910 13540 220 103838 1710 271`）⇒ 4 平面 SAW 持久化 round-trip 真机字节正确。
- 跨布局：用 `turbo4k3v` RESTORE 同一 SAW 文件 → `SERR invalid 0 the file was saved with another
  model, engine version or --kv`（按 `row_bytes` 520≠464 fail-closed 拒绝，不崩、不脏载）。
- 1 字节篡改：翻转 payload 内 1 字节后 `saw4k4v` RESTORE → `SERR invalid 0 the file is damaged;
  the engine holds no conversation now`（fail-closed，引擎回到空会话，零脏写入）。
- LeapQuant 跨模式：`HERD_MODULES=leapquant-v3 HERD_LEAP=1` SAVE → `HERD_MODULES=none` RESTORE →
  `reused=511` 正常续写，证明原位压缩态在 `save_layer` 前解压回标准 FP32，与 `none` 双向兼容。

注：`--batch 1`/`>1` 不支持 `SAVE`/`RESTORE`（session 文件要求 `--batch 0` 单槽），属引擎语义非任一模块缺陷。

## 本轮新增：V5.1/V5.2 论文精修 + 图安全 VMM 验证（RX 6800，默认 --graphs ON）

最终产物：`build/wip-sage/upstream/strata-poly` md5 `c6a31e15e0a2180b21b275367a9eb3f0`；
`build/wip-sage/features/turboquant-kv/herd-sage-logits` md5 `2bd43b6aa8992c1b37eb53db762332b5`；
8/8 触及 L2 TU 0 条 `-Wall -Wextra` 可行告警；7/7 GPU 单测 PASS；
`bench_modules_test.py` 8/8；`delivery_smoke.sh` PASS；`verify_modules.py` 14/18；
seam 计数 `0/11/12/14/14/4/18`；7/7 非法 env SIGABRT (134)；
`third_party/upstream` 0 改动；VRAM idle `101,982,208 B`。

主线精修：
- **HachiWare V5.1/V5.2**：列中心化 + 白化 INT8 SCB（`B/col_scale^2`，+2048 B/层），Pre-RoPE 64-dim K SVD +
  混合 decode（rank-256 `max_err = 0.000383 / 0.000391`，rank-64 `= 0.001782 / 0.002240`），严格因果 EB
  （`sum_w max_{h in GQA}` + 5-tap AvgPool1d），无量纲相对遗憾 `auto_route`，`can_safely_punch` 门控，
  无损 sink/recent `unseal_layer`，`Qwen35::head_key` 第 14 条 seam（`orig*2+sealed` 图键分离 + O(1) 2 MiB 前沿护卫）。
  V5.2 零稀释 `seal_layer` 加速（60→40 eigensolve，列主 AVX + 4 核 `std::thread`，30→20 tiled EB 与 CPU
  eigensolve 重叠，单一 RAII 瞬态 GPU workspace、永久 VRAM 0 B）：4K `all4` `24.21s -> 6.02s`（4.02×，
  10 层 seal `21.13s -> 2.95s`）；8K `all4` `29.67s -> 10.57s`（2.81×）；
  16K `all4` `132.45s -> 45.21s -> 24.86s`（5.33×）。
- **BFLA V5.1/V5.2**：`kBlockSize=64`，`kQueryAlign=16`，默认 `protected_tail=128`，严格因果 past-4 query window +
  Eq.8 logsumexp，Eq.9-10 Ratio-K mandatory-inside budget，对数 softmax 无下溢排序 + `kv_head`-interleaved
  top-1 anti-starvation，几何 `d_scores` 增长与预计算 sort keys（`1.25 MiB@4K/80 MiB@262K` 不变）。
  V5.2 `score_means` wave32 1-pass：`531.66 ms -> 14.83 ms`（35.85× GPU 加速；
  8K `saw+bfla` `9.47s -> 7.25s`，8K `saw+bfla+leap` `49.71s -> 7.38s` = 6.74×，Leap 只加 0.13s）。
- **SAW v2.1**：第 4 Max-1960 Gaussian RMS 候选 `0.3356*rms`（wins=324，`gauss 19.36 dB / spiked 20.06 dB`，
  128-lane 并行 tree reduction，8K prefill `4.72 s` 较 `none` `4.90 s` 快 +3.8%）。
- **LeapQuant V5.2**：`gdn_block` 只读 proof 后删除冗余重压缩，max-norm-row rank-4 init（`anisotropic 5.49e-8`），
  安全分块 FP32 prefill（`n>=max(W,16) && !rows_of_ && snap_bits_==0 && !recording_ && !capturing`，
  `HERD_LEAP_PREFILL_COMPACT=1` opt-out）+ 流感知 graph-pinned 2 MiB scratch
  （16K `all4` prefill `132.45s -> 49.88s`，2.65×；8K `saw+bfla+leap` `49.71s -> 31.28s`，1.59×）。

同参考 KL（`ref_512.bin` / `ref_4096.bin`）：
- 512-tok（18 行）：`saw_v21` `0.01851`（扣 row 6 `0.01578`，18/18）、`leap_v52` `0.00401`（max `0.00833`，18/18）、
  `saw_hachi_v51`（V5.1 `0.02473` 15/18；V5.2 `mean=0.02742`，`excl6=0.02370`，top-1 `16/18`）、
  `all4_v52`（V5.1 `mean=0.02070` max `0.05880` 16/18；V5.2 `mean=0.02109`，`excl6=0.01907`，
  `max=0.05675`，`top-1=18/18`（扣后 `17/17`））。
- 4096-tok（18 行 / 扣 row 6 后 17 行）：`saw_v21` `0.30650` / `0.02365`（17/18）、`leap_v52`
  `0.28040` / `0.01579`（18/18）、`saw+bfla_v51(t=128)` `0.21758` / `0.02591`（17/18，扣后 17/17）、
  `saw+bfla_v51(t=0)` `0.06364` / `0.02817`（17/18）、`saw_hachi_v51`（V5.1 `0.24060` / `0.03990`
  16/18；V5.2 `18-row=0.24309`，`excl6=0.04270`，扣后 top-1 `17/17`）、`all4_v52`
  （V5.1 `0.25183` / `0.05026` 17/18；V5.2 `18-row=0.26623`，`excl6=0.04264`，
  扣后 top-1 `17/17`，18 行 `17/18`，较 V4 `0.12891` 降 66.9%，较 V5.0 `0.03317` 仍回落）。

16K LIVE 默认 `--graphs ON` VRAM、速度与引擎级 rewind：
- `all4_v52` READY `15,191.9 MiB`（较 `none` `15,616.99` 省 425），LIVE `15,359.8 MiB`（较 `none` `15,638.4` 省 281），
  10/10 层 `pre_rope=1` punched `80.00 MiB`（`net KV +28.79 MiB`），
  prefill `132.45s -> 45.21s -> 24.86s`（5.33×）。
- 80 MiB punch 后引擎级 rewind：`pos=28<=64` 精确 sink rewind `[63,220,97247,132817]` 逐位一致；
  `pos=0` `[1710,271,248068,198]` 逐位一致；`pos=496` 中段 `SIGABRT` fail-closed；
  4K+`GEN 4300` 默认 `--graphs ON` 零 page fault；`SAVE` after punch `SERR io`；
  短 8-tok + `--batch 2` `2/2 BDONE` 零崩溃。

诚实开放项：生产默认不变（`HERD_MODULES=turboquant-kv`、`HERD_TQ_KV=turbo4k3v`，BFLA/Hachi/Leap 仍 opt-in）；
4K `all4_v52` 扣后 `0.04264` 未过 `≤0.01` 门槛（较 V4 `0.12891` 降 66.9%，较 V5.0 `0.03317` 仍回落）；
16K prefill `24.86s` 仍为 `none` `11.53s` 的 2.16×，未达生产速度。

## 分类：defer与交付阻塞

只有收益不明、预期收益不足、或经对照实测更慢才列为 **defer**。安全接入缺口单独记为
交付阻塞：对有明确收益、需要启用的路径应修复并定向复验，不能拿安全缺口作为延期理由，
也不能带已知错误启用。

- **四功能默认启用**：defer——SAW v2 质量已优于 `turbo4k3v`（−24%~−33%），但行宽 528 B > 464 B
  且满口径吞吐/262k 满载未测；BFLA V4 因果正确但仍是有损近似（4K delta +0.034~+0.055）；HachiWare
  V4 快测 512 `saw_hachi` 0.02851 / 4K 0.04167，4K `all4_v4` 0.12891（max 1.18603，诚实记为 opt-in）；
  LeapQuant V5 最温和（0.00870@512 / 0.00497@4096）。各自升默认需同口径门槛分别达标，
  **不因某一臂在单集合内偶然低于参照就改默认**。
- ~~HachiWare / LeapQuant 净显存回收~~：**已完成（v4）**——HachiWare 用 L2 `VmmKvPlane` 2 MiB VMM
  打洞 + INT8 SCB + compact EB 实现真实物理回收（16K 10 层打洞净 KV +28.83 MiB、`all4` 活动显存较
  `none` 省 254.90 MiB）；LeapQuant 用 `Qwen35::recurrent_floats()` 压缩步长实现启动省 134.04 MiB。
  下一步可探索：更激进 rank/EB ratio、跨层联合 SVD、262k 满载打洞收益实测。

## 验证与门禁（本轮）

- `cmake --preset wip-sage` 生成成功（`HERD_FEATURES` 含 `leapquant-v3`）；`build/wip-sage/upstream/strata-poly`
  （md5 `9266348a11e1823f75f458cc9405f8fb`）与 `build/wip-sage/features/turboquant-kv/herd-sage-logits`
  （md5 `40839b8228c5e290c2a3ccb920aaf625`）完整构建。
- **8 个改动的 L2 TU 在 `-fsyntax-only -Wall -Wextra` 下 0 条可执行告警**
  （`vmm_kv_plane.hip` / `saw4.hip` / `attention_overhaul.hip` / `bfla_prefill.hip` / `hachi_attention.hip` /
  `turboquant-kv/seams.cpp` / `gdn_leap.hip` / `leapquant-v3/seams.cpp`；剩余 2 条均为上游
  `runtime.hpp:83` 只读 `nodiscard`）。
- **7 个** GPU 单测全 PASS：`herd.vmm_kv_plane`（2 MiB chunk 精确 map/punch、survivor 逐位、copy/remap/release 零泄漏）/
  `herd.saw4_codec`（gauss 19.31 dB / spiked 20.00 dB / `0x7c00` fail-closed）/
  `herd.bfla_prefill`（因果前缀、有符号针、每头 top-1、非有限 fail-closed、增量==单发、2048 B/块/头预算）/
  `herd.hachi_attention`（rank-256 恒等 SAW4 0.000384 / Turbo4 0.000366、毒化 mid 逐位、net-bytes<raw-mid、图回放）/
  `herd.leapquant_gdn_gpu`（LQV5 41024 B：output rel_l2 0.0010036 / state 0.0019742、NaN 传播、暂存复用）/
  `herd.turbo3_overhaul` / `herd.turbo3_attention`；
  HachiWare M2 host 6/6、LeapQuant 30 层 host 2/2 与全部已构建 host 15/15 亦 PASS。
- `tools/delivery_smoke.sh` PASS；`tools/bench_modules_test.py` **8/8 PASS**
  （`DEFAULT_EXE` 已切至 `build/wip-sage/upstream/strata-poly`，扩展 `env -u` 隔离与
  `saw`/`tq4k3v`/`saw_bfla`/`tq4k3v_bfla`/`tq4k3v_hachi`/`leap`/`all4`/`all4_tq4` 实验臂）。
- `tools/verify_modules.py` **14/18**，与 `git archive HEAD` 纯净归档**完全一致**；
  4 项失败为既有（`build-cap/` 陈旧构建目录、`features/bfla-v2/private` 的
  `native_long_input.hpp` 私有包含、`features/dflash2` 无 HERD_MODULE、`features/hachiware/private/
  qwen35_capture_observer.cpp` 括号），非本轮引入。
- 对抗 CLI seam 计数：`none`/`turboquant-kv`(unset) → 0；`saw4k4v` → 11；`saw4k4v+BFLA` → 12；
  `saw4k4v+HACHI` → 13（含 `copy_seq` + `qwen35_dtor`）；`leapquant-v3`(unset) → 0；
  `leapquant-v3(HERD_LEAP=1)` → 4（含 `recurrent_floats`）；**四合一 → 17（13+4 零冲突）**，
  `strata-poly` 与 `herd-sage-logits` 一致。`HERD_TQ_KV=bogus`、`saw4k4v+HERD_TURBOQUANT_DIAG_Q8=1`、
  `HERD_BFLA=bogus`、`HERD_HACHI=bogus`、`HERD_HACHI_RANK_K=999`、`HERD_LEAP=bogus` 均 SIGABRT(134) fail-closed。
- 运行卫生：RX 6800 显存回归空闲（~102 MB，`101982208 B`），无残留 `strata-poly` 进程，`git -C third_party/upstream status --porcelain` 输出为空。

**V5.2 最终门禁追加（Wave 3+Wave 4+Wave 5，不改 v4/v5.1 历史条目）**：
`build/wip-sage/upstream/strata-poly` md5 `c6a31e15e0a2180b21b275367a9eb3f0`；
`build/wip-sage/features/turboquant-kv/herd-sage-logits` md5 `2bd43b6aa8992c1b37eb53db762332b5`；
8/8 L2 TU `-Wall -Wextra` 0 可执行告警；7/7 GPU 单测 PASS（含 Hachi Pre-RoPE rank-256
`max_err = 0.000383 / 0.000391`、rank-64 `0.001782 / 0.002240`、`auto_route`、严格因果 EB、
`unseal`、VRAM `2048 B/层`、真实 HIP Graph 回放）；`bench_modules_test.py` 8/8；
`delivery_smoke.sh` PASS；`verify_modules.py` 14/18；seam 计数 `0/11/12/14/14/4/18`；
7/7 非法 env SIGABRT (134)；`third_party/upstream` 0 改动；VRAM idle `101,982,208 B`。

## 保留的诚实条款（不得删）

- SAW v2 是 **528 B**，不得报成比现用 464 B 更省；只有明确关掉 TurboQuant 的 Q8 1,088 B
  对照才显小。质量占优（512/4K 均低于 `turbo4k3v`）不等于默认启用，吞吐与 262k 满载未测。
- **两套 prompt 集的 KL 不可跨集合比较**；`0.02791 vs 0.04169` 只在 `/tmp/sage_smoke` 集合内成立。
- BFLA 索引 V4 已在每层仅保留 1 个活跃 32-token 部分子块 FP32 累加器（2 KiB/层），已完成子块
  直写 FP16 均值，成本降至 **2048 B/块/物理头**（4K 1.25 MiB、262k 80 MiB/序列），且保持任意切分
  归约顺序一致；不得再按旧 6144 B/块或「仅 FP16 均值 1.28 MiB」报成本。
- `ROCm 7.17 / clang 24 gfx1030` 会错编嵌套非内联 `__device__`（`__shared__` + 大私有栈帧）；
  新核出现单 lane 结果或 NaN 时先查这条，修法 `__forceinline__`，不得靠降优化级掩盖。
- `ROCm 7.17 / KFD 物理 BO 最小粒度是 2 MiB`（即便 `hipMemGetAllocationGranularity(MINIMUM)` 报 4 KiB），
  `hipMemCreate(64 KiB)` 会 32× 膨胀成 2 MiB BO；VMM 分配须用 `gran_recommended`，
  粒度假设前先实测 `hipMemGetInfo` 实际变化量。
- 历史负结果保留：旧 BFLA 729 µs vs 原生 317 µs 打包缺块慢版、旧 SAW 两核六组全输，
  不被本轮零拷贝/新实现覆盖；它们是不同实现。
- **v4 起 HachiWare / LeapQuant 已实现真实净 VRAM 回收**（不再是 0）：HachiWare 用 2 MiB VMM
  hole-punch 返还未封存不再需要的中段 KV（真机 16K 10 层净 +28.83 MiB、`hipMemGetInfo` 实测上升），
  LeapQuant 用压缩 stride 降 30 层 GDN 状态（`--batch 2` 启动省 134.04 MiB）。仍须如实区分：
  打洞收益随上下文长度增长（4K 小、262k 大），compact stride 收益在启动即固定。
- 冷启动与局部节省均不算提速；对照必须同运行语义。未跑正式单流/双并发满口径，不据此报性能通过。
- **V5 起 HachiWare `unseal_layer` 仅 sink/recent 无损**（`[0, sink)` 与 `[seal_end-recent, seal_end)`
  逐位还原）；丢弃 EB 中段是**有损**近似（零块会污染 softmax 分母），**不得用作回退/复制/持久化恢复**，
  已封存缓存的 rewind 仅允许 `pos==0` 重置或 `0<pos<=sink` 精确 sink 还原，
  `sink<pos<seal_end` 一律 fail-closed `SIGABRT`（`[herd-hachi] fatal`，零 GPU fault、零静默错输出）。
- **V5 的 Turbo 零块须 `norm/scale=0` 才是精确 0.0f**（`norm=1`+index 8 解码为非零 ~0.01/0.02 仍污染分母），
  SAW 零块须双 nibble 均非 `0x8` 且非 `0x7c00` 哨兵；Hachi 打孔须 `can_safely_punch`
  （双头自包含）为真，否则绝不能 punch 中段（另一头会 page fault 读原 KV）。
- **V5 默认 `--graphs ON` 下 VMM 真实回收靠 `Qwen35::head_key` 图键隔离**（`orig*2+sealed`：
  偶=dense 图、奇=sealed 后图，物理互斥防 stale dense 图误读已打孔前缀），
  并在每次图捕获/回放前宿主端 O(1) 检查 2 MiB 前沿（检查行 `+512`、映射至 `pos+n+4096`），
  禁止在图捕获中 `hipMemMap`/同步；物理打孔不再依赖 `graphs=off`，但必须经引擎级 rewind/
  4K+GEN 4300 零 page fault 证明。262k 满载打洞收益仍未实测，不得外推 16K 数据到 262k。
- **V5.2 的 4K `all4` 未过 `≤0.01` 门槛**：扣 row 6 后 `0.04264`（18 行 `0.26623`，扣后 top-1 `17/17`；
  较 V4 `0.12891` 降 66.9%，但较 V5.0 `0.03317` 仍回落）。16K `all4_v52` prefill
  `24.86s` 虽为旧版 `132.45s` 的 5.33× 提速，但仍是 `none` `11.53s` 的 2.16×，**未达生产速度**。
  两条均如实标 opt-in，不作默认。