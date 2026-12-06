# v6 release manifest (2026-12-04)

Scope: Prime6-3.5GB and Prime6-2GB only (Prime8 is not in this release).

## Prime6-3.5GB — HF `Luigi/Prime6-3.5GB-meeting-summarizer-zh-LiteRT` @ `33c5483035b754c3b7f8548462ff4244b6aeaf72`

| File | Bytes | SHA-256 |
|---|---|---|
| `README.md` | 3153 | `54bbfa6a950b23d815b43177e4c642b4b2a2659869455281892afbef7433238c` |
| `auxiliary.tflite` | 2792660 | `a38e79f2ccf8ce4bea6488192e83ac51ef03f3b30c7d7d8b3ad1346bb26f20c2` |
| `chat_template.jinja` | 20161 | `35b7d0641b6fb4ee41c3bc623e85bdb7d583c40f6ae9f24514ae58a9d57119f3` |
| `embedder_quantized.tflite` | 348137600 | `ea2311b93a48e405e1fc1f130bfb48f86cc86af11816339da7e7d0271dc33f64` |
| `per_layer_embedder_quantized.tflite` | 1421880640 | `22d61d92b9f8dd2e7a2340130bdf06390bc6d477d79205b284fa1d4cee521ccd` |
| `prime6_3p5gb_main.tflite` | 2661100416 | `8f3576ea4683a767769feb666bef322e1754b13b2a2ac2dec2f2b07e4f186b51` |
| `prime6_3p5gb_main.tflite.ids` | 126944 | `44e862a85803c46681396f9646f4aa0a6a6602347eb178f5407522a429ac281e` |
| `prompts/summary_prompt.txt` | 1593 | `deaef7358a517c839246c9121062b37dc9319b0764e79800f3a4fcdc77b483c2` |
| `prompts/title_prompt.txt` | 331 | `5c6c9463945e8f2365e33f30b83beaa8a7ffe9c16756f8abe36d10d9a1faa1c3` |
| `sampler_profile.json` | 1111 | `519b13aa7d44d6ef20413f5d318ee92e7d55f87219ab430811a0099f9326e55a` |
| `tokenizer.json` | 32169626 | `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f` |
| `tokenizer.spiece` | 4689013 | `e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03` |
| `tokenizer_config.json` | 3728 | `b8045a4576903e86903291d5cbdd4adfc8859e9ce3c98621bdbd957f73ed394b` |

Fetch from `https://huggingface.co/Luigi/Prime6-3.5GB-meeting-summarizer-zh-LiteRT/resolve/33c5483035b754c3b7f8548462ff4244b6aeaf72/<file>`.

## Engine — HF `Luigi/Prime6-mfa-engine` @ `0218b137c90ecd0e8b5aa7674b3286eec3a9da98`

```
da27c0d6e59460248b1032610e924bc0f518a1229d2e3b081e0a229be51ab1c8  android-arm64-v8a/libLiteRt.so
f098aeb46abbe3f182641bad39a2ffb03c3469105275cb9559607a75c83d5198  android-arm64-v8a/libmfa.so
da75dcbe6026a3e08d01bfe86860159432051b329a84deb5ee042ce9b8e1a302  android-arm64-v8a/libomp.so
14d36bebc95ba9bd88608b7a980d9d8050cc7cae7c1764a25349c0bb3c0de795  android-arm64-v8a/mfa_host
```

iOS: not built (needs macOS + Xcode; exact steps are in the engine card). Android arm64-v8a: rebuilt from the published source with NDK r27c on 2026-12-04; builds cleanly but is not byte-identical, so the hashes above pin the A53-tested files.

## Prime6-2GB — HF `Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT` @ `c740721fddc6dfc27e44af031b9f7e4c3ab9f11e`

Checkpoint `D2_sub25_p5` (source `~/.cache/v6_goal2_sub25_ckpt/D2_sub25_p5_qat.wover.safetensors` → `model_split_lm_D2_sub25_p5.tflite`). Same split-graph layout as Prime6-3.5GB; embedders, auxiliary graph, tokenizer and prompts are byte-identical to the 3.5GB repo.

| File | Bytes | SHA-256 |
|---|---|---|
| `README.md` | see repo | (model card, not pinned) |
| `.gitattributes` | 1688 | `b4d4a71f9eb8abc3f27b0bc3c3c03cfaa4e3a1b2bd51818959e03e7469239b20` |
| `auxiliary.tflite` | 2792660 | `a38e79f2ccf8ce4bea6488192e83ac51ef03f3b30c7d7d8b3ad1346bb26f20c2` |
| `chat_template.jinja` | 20161 | `35b7d0641b6fb4ee41c3bc623e85bdb7d583c40f6ae9f24514ae58a9d57119f3` |
| `embedder_quantized.tflite` | 348137600 | `ea2311b93a48e405e1fc1f130bfb48f86cc86af11816339da7e7d0271dc33f64` |
| `per_layer_embedder_quantized.tflite` | 1421880640 | `22d61d92b9f8dd2e7a2340130bdf06390bc6d477d79205b284fa1d4cee521ccd` |
| `prime6_2gb_main.tflite` | 1649148428 | `11fe237a62835233398ae481b8d57a34e1268bb92548e76099a0b7bdbd182072` |
| `prime6_2gb_main.tflite.ids` | 126944 | `e8c6a7998b85b5224a38760459ef9cb23edab64297df9fdbb0803c28e0c5b340` |
| `prompts/summary_prompt.txt` | 1593 | `deaef7358a517c839246c9121062b37dc9319b0764e79800f3a4fcdc77b483c2` |
| `prompts/title_prompt.txt` | 331 | `5c6c9463945e8f2365e33f30b83beaa8a7ffe9c16756f8abe36d10d9a1faa1c3` |
| `sampler_profile.json` | 1111 | `519b13aa7d44d6ef20413f5d318ee92e7d55f87219ab430811a0099f9326e55a` |
| `tokenizer.json` | 32169626 | `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f` |
| `tokenizer.spiece` | 4689013 | `e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03` |
| `tokenizer_config.json` | 3728 | `b8045a4576903e86903291d5cbdd4adfc8859e9ce3c98621bdbd957f73ed394b` |

Fetch from `https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT/resolve/c740721fddc6dfc27e44af031b9f7e4c3ab9f11e/<file>`.

Metrics: LiteRT d3 0.6145, crit2 53/54, crit7 54/54, Check A 7/7, Check B-20 14/14, B-11 5/7, RSS 2.25 GB (host). Contradiction rate, unsupported rate, A53 RAM/speed: non mesuré (A53 occupé, mesure différée, 2026-12-05).

KL check (`~/.cache/prime6_mobile/scripts/kl_dump.py` + `kl_cmp.py`, 4 prompts of 2k–8k tokens, 64 positions each): 2GB split graph vs the 3.5GB split graph, KL mean 0.839, median 0.284, max 9.16 (different models, not a fidelity figure). Fidelity vs reference (Arm B, `p5_kl_2prompt.log`): ivod KL mean 0.361 / median 0.015 / top-1 0.832; ali KL mean 0.544 / median 0.058 / top-1 0.750. The 3.5GB "mobile fused" layout was not built for 2GB: it already loses too much for 3.5GB (KL 3.53), and the 2.5-bpw weights have no mapping in that layout, so the split graph is the shipped layout.

Note: the engine card now has iOS build steps and a rebuild note.

## Card revisions after 2026-12-06 (weights unchanged — pin on the revisions above)

| Repo | Card revision | Change |
|---|---|---|
| Prime6-3.5GB | `991d9312e12907ee65b160a870cda2c6913a7468` | README + manifest.json: Note 10+ numbers, direct links, d3 0.698, softcap by app |
| Prime6-2GB | `f92e179f67ab15a47f6ab30ce41bd13a799f11a1` | README + manifest.json: Note 10+ numbers, final Hydrogen Crit 1/4 (67/67), manifest README sha re-aligned (previous card rev `9999e97e`) |
| Engine | `d8b0d9a83a206a7a088d9412ec1402d7e52d38c5` | README: softcap fix, Note 10+ numbers; `SHA256SUMS` verified OK against `dist/android-arm64-v8a/` |
