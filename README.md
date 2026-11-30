# umamusume-character-build

用于把上游项目产出的 `prompt`、`voice` 与可选 `image` 数据，构建成 `umamusume-agent` 可直接消费的角色卡目录（`characters/<character_slug>/`）。

这里的“角色卡目录”是本项目的消费契约。目前 `--include-images` 只打包普通角色立绘，未实现 SillyTavern 所需的嵌入角色数据的 PNG 角色卡导出。

## 前置数据来源

现役角色的 roleplay prompt 以相邻 `umamusume-agent/characters` 为准，克隆参考录音和配套台词以 `umamusume-anime/characters` 为准。在 build 仓库根目录运行：

```bash
uv run python scripts/sync_character_assets.py          # 列出 build 中需要更新的文件
uv run python scripts/sync_character_assets.py --apply
```

只补录 crawler 新增的角色时，在 build 根目录运行下面的命令。省略 `--apply` 可以预览待补名单。

```bash
uv run python scripts/sync_character_assets.py --new-prompts-only --apply
```

此模式从相邻 crawler 的 `results/roleplay_prompt/<角色>/<角色>.md` 读取正文，补到 `result-prompts/`，包括友人和 NPC。已有同角色的 Markdown 或文本稿会保留。`_notes/` 中的溯源笔记只供查阅。

完整同步会更新构建输入、现役角色卡的 `prompt.md` 和配置里的 `system_prompt`，并从 anime 导入参考音频、配套台词和语音配置。音频范围为索引中的赛马娘，以及骏川手纲、桐生院葵、秋川理事长。覆盖前的本地文件保存在命令打印的 `audio-reviews/backups/sync-*/`。可用 `--agent`、`--anime`、`--crawler` 指定来源。默认采用 agent 的现役 prompt，需要用 crawler 覆盖时可加 `--prefer-crawler`。

### 从 DPKG 重建筛选用语音库

```bash
uv run python scripts/import_dpkg_voices.py
```

脚本读取 `results-dpkg/dpkg-voices/` 和 `results-dpkg/dpkg-character-voice/`，用相邻 crawler 的 `umamusume_characters.json` 同时核对目录 ID 和日文名。WAV 与同名日文台词导入为 `result-voices/<英文名>/<原始文件名>.wav` 和 `<原始文件名>_jp.txt`；已有角色沿用原英文目录拼写。旧库里同角色、相同日文台词只有一个非空译文时，同时保留 `_zh.txt`。可用 `--index`、`--source`、`--output` 更改路径。

日常筛选直接读取 `result-voices/`，可以保留空的 `results-dpkg/` 目录。仅在两套 DPKG 导出就绪、需要重建候选库时运行导入命令。新库准备完毕后会整体替换输出目录。旧库完整保存在命令打印的 `audio-reviews/backups/dpkg-*/result-voices/`；以前的筛选报告中指向旧库的路径可以在这里找回。重建需要能容纳一份完整新库的磁盘空间。

用当前算法生成新参考供对听，给每次试听指定新的输出目录：

```bash
uv run python main.py -c "Admire Vega" --workers 4 \
  --characters-dir audio-reviews/vega-review/build \
  --audio-review-dir audio-reviews/vega-review/top5
```

普通构建默认写入 `characters/`。没有 DPKG 数据的角色（如骏川手纲）可通过上面的资产同步保留 anime 的手选参考。图片打包仍可单独从 `result-images/<角色英文名>/` 读取。常规构建使用本仓库的 `umamusume_characters.json` 和可选的 `character_name_overrides.json`。

## 输出目录

构建输出到 `characters/`，并保持角色目录结构不变：

```text
characters/<character_slug>/
├── config.json
├── prompt.md
├── reference.wav
├── reference_jp.txt
├── reference_zh.txt
├── audio_selection.json
├── audio_top5.csv
├── JSF_<character-name>.png
├── JSF_2_<character-name>.png
├── JSF_3_<character-name>.png
└── ZF_<character-name>.png
```

## 安装依赖

```bash
uv sync
```

默认使用 `third_party/RoleTone` 的 WavLM-SV 评分核心，不启动 HTTP 服务。主项目只增加 `transformers` 依赖，不需要安装 RoleTone 的 FastAPI 服务依赖，也不需要 S2 Pro、ASR 或情绪识别模型。

自动读取 `third_party/RoleTone/modelsweights/huggingface/hub/models--microsoft--wavlm-base-plus-sv/` 的本地快照。也可用 `--speaker-model-path /path/to/snapshot` 指定包含 `config.json`、`preprocessor_config.json`、权重文件的目录。构建不会联网下载模型；缺失或加载失败会明确回退到规则排序，并记录原因。

## 使用方式

只构建单个角色（推荐）：

```bash
uv run python main.py -c "Admire Vega" --workers 4
```

构建所有可匹配角色：

```bash
uv run python main.py --workers 4
```

构建时同时打包角色图片：

```bash
uv run python main.py -c "Admire Vega" --workers 4 --include-images
```

只给已构建角色补充图片：

```bash
uv run python main.py --images-only
uv run python main.py --images-only -c "Admire Vega"
```

预览不落盘：

```bash
uv run python main.py -c "Admire Vega" --dry-run --workers 4 --verbose
```

## 说明

- 音频目标是“角色平常说话方式下，清晰、完整、稳定”的单条音色克隆参考。`config.json` 的字段名、层级、类型和模型默认值保持旧契约，默认仍写入 `voice_config.model="IndexTTS2"`；需要时可显式加 `--tts-model FishSpeech`。该参数仅设置输出契约的模型名，不会调用 TTS 服务，也不会影响筛选算法。`no_voice` 仍为字符串 `"true"` / `"false"`。
- 筛选报告独立写入 `audio_selection.json`，不向 `config.json` 塞入评分字段。新的参考音频统一导出为 `reference.wav`，消费端应使用 `voice_config.ref_audio_path` 指向的实际文件，而不写死 `reference.mp3`。
- `clone-reference-v3` 优先去除首尾多余静音后 **8–15 秒**的完整对白，有效语音至少 **6 秒**。另保留 **6–18 秒**候选作为时长兜底；只有短于 8 秒的片段才将有效语音下限放宽至 4.5 秒。非语音比例仍不超过 **35%**，最长内部非语音间隔不超过 **1.2 秒**。
- 先用文件头排除不足 6 秒的音频，再检查解码、非有限采样值、近乎静音和明显削波。只有通过基础门槛的音频才运行音高分析。`--max-candidates` 限制进入规则分析的文件数，优先 8–15 秒且接近 12 秒的文件；一般无需设置。`--speaker-candidates` 则只限制后面的 RoleTone 计算，默认 30。
- Silero VAD 使用整数采样点边界，避免秒数舍入；失败会明确警告并在报告中标记幅度切分回退。幅度切分不能验证人声，低置信度候选会扣分。
- 规则分析统一使用 CPU Silero + pYIN，分析音频先重采样到 16 kHz。`--workers` 并行处理独立文件。RoleTone 在主进程只加载一个模型，默认 CPU；可用 `--speaker-device mps` / `cuda` 调整，缓存按设备区分。
- 不再用频谱质心、所谓“鼻音比例”、绝对音高起伏淘汰自然声线。音高仅在 VAD 语音区间内的可靠发声帧上统计，过大的相对音高变化（半音）和音量变化仅小幅扣分。普通日语长音（如 `トレーナー`）、`あの景色`、纯假名句子及正常长度的完整台词不再误罚。
- 信任上游日语文本，不运行 ASR。标点仅小幅扣分；明确写出的笑声/短促叫声/哈欠、重复句子等列入需复核的表演组。这些是规则线索，不能证明实际情绪，也不会把所有活泼语气都当成缺陷。未接入 LLM 文本语义标注。
- 音频哈希相同或去标点后的日语台词相同，只保留规则排名更高的一条参与投票和 Top 5；其他记录保留 `duplicate_of`。这会合并同一句的不同演绎，适用于当前普通对白单参考的目标，不用于情绪参考库。
- 从去重后的合格音频计算角色内半音跨度、音量跨度的中位数/MAD，只对明显离群值小幅扣分，不奖励平淡声线。这个统计方式借鉴 `voice-clone-analysis/audio/character_stats.py`。
- 规则取前 30 条后，每条只提取一次 WavLM-SV x-vector，再计算两两余弦矩阵。代表性是与低表演风险候选的余弦中位数，排除自身；至少需要 3 条低风险候选。最终按 **表演风险组 → 时长组 → 声线代表性 → 规则分 → 路径** 排序。仅短名单内进行声线重排，其余候选保留规则顺序排在后面。相似度不是角色识别概率，也不使用 RoleTone 的固定 match 阈值。
- 特征与向量缓存在 `.cache/audio-selection/`，按音频内容、裁剪边界、算法/模型/依赖版本等区分；文字规则每次重新计算。报告包含缓存命中数、实际使用的排序方式及回退原因。`--audio-ranking rules` 可关闭 RoleTone。
- 输出保留原采样率与声道，使用 WAV PCM 24-bit，避免再次有损编码。只在能量检测的首尾边界外保留 150 ms 余量后裁剪，不截取中间句子、不拼接、不变速、不降噪或归一化；参考文本保持原样。报告记录源文件 SHA-256、裁剪采样点、指标、评分分项、告警、拒绝原因和排名。
- 构建以 `result-prompts/` 为主：只要 prompt 存在，就会构建角色目录。
- 如果 `result-voices/` 中缺少该角色音频（或音频全不合格），也会继续构建，并在 `voice_config` 写入 `"no_voice": "true"`。分析失败不会重新变成合格，也不会从不合格音频里强行挑一条。
- 日语文本按 `_jp.txt`、`_ja.txt`、同名 `.txt` 依次查找，中文翻译单独读取 `_zh.txt`。缺失、空白或无法读取的日语文本会使候选不合格；不会拿中文翻译充当日语参考文本。输入支持递归目录中的 WAV/MP3/FLAC/OGG/M4A（由本机解码器支持情况决定）。
- 角色名优先通过 `result-prompts/*.md` 与 `result-voices/<角色英文名>/` 自动匹配。
- `umamusume_characters.json` 只用于角色名与元数据映射，不决定构建角色列表；角色列表来自 `result-prompts/`。新版 schema-v2 会读取 `characters[].name_cn/name_en/name_ja/wiki_title`，旧版扁平字典仍然兼容。可用 `--character-map-path` 指定其他索引文件。
- 若存在 `character_name_overrides.json`，其“中文名 -> 英文名”记录会覆盖索引中同一英文名的中文名；可用 `--name-overrides` 指定其他文件。英文名匹配会忽略空格、点号与撇号，例如 `Curren Bouquetdor` 可匹配索引中的 `Curren Bouquetd'or`，但输出目录仍保留 prompt 的稳定英文名。
- 可通过 `--include-images` 打包 `result-images/<角色英文名>/` 下的 `Jsf_*` 与 `Zf_*` 图片到角色目录（保留原始图片扩展名）。`Jsf_*01` 会命名为 `JSF_<角色英文名连字符>.png`，`Jsf_*02` / `Jsf_*03` 依次命名为 `JSF_2_<角色英文名连字符>.png` / `JSF_3_<角色英文名连字符>.png`；`Zf_*` 仍命名为 `ZF_<角色英文名连字符>.png`。
- 可通过 `--images-only` 给 `characters/` 中已构建的角色补充图片，不会重建 prompt 或重新筛选音频。

## 试听与手动指定

把测试构建和 Top 5 放到独立目录，保留原有 `characters/`：

```bash
uv run python main.py -c "Tsurumaru Tsuyoshi" --workers 4 --verbose \
  --characters-dir audio-reviews/my-review/build \
  --audio-review-dir audio-reviews/my-review/top5
```

构建目录有 `audio_selection.json`；试听目录中有前五名的 WAV 和对应文本。再次试听时请换一个新的 `--audio-review-dir`，已有角色试听目录会被拒绝复用，避免旧排名音频残留。`--dry-run` 只打印排名，不写构建、报告或试听文件。

每次构建都会打印前五名的源音频路径，并将排名保存到 `audio_selection.json` 的 `top5` 和 `audio_top5.csv`。默认采用第 1 名。已保存试听决定的角色按指定录音构建，算法排名仍可用来对听。JSON 中的 `rank` 是最终名次，`score` 是规则分，`representativeness_cosine` 是声线代表性。

## 接入探索项目中的更多音频

无需复制素材，使用额外的角色音频根目录（可重复传入）：

```bash
uv run python main.py -c "Tokai Teio" --workers 4 \
  --extra-voice-dir "/Volumes/ZHITAI2T/dev/voice-clone-analysis/voicedata_set/dpkg-voices" \
  --characters-dir audio-reviews/external/build \
  --audio-review-dir audio-reviews/external/top5
```

也可添加 `wiki-voices`、`dpkg-character-voice` 根目录。通过角色索引 ID/完整中日英文名匹配，例如 `1003-トウカイテイオー`；递归读取剧情子目录，不做模糊子串匹配。输出记录所有源目录和绝对路径。额外根目录不存在会报错，避免外置盘未挂载时误以为完成了合并。

本次复用探索项目的角色相对统计、递归素材发现、ID/日文目录适配、候选 CSV 导出思路。其 RoleTone 适配器尚未实现，因此这里直接调用随项目复制的 RoleTone；不接入该项目的拼接参考、TTS probe、ASR 或训练数据导出流程。

## 手动选择

已确认某条更合适时，可以直接指定（只能用于单个角色，仍需满足音频/文本门槛；报告会标记 `selection_mode=manual`）：

```bash
uv run python main.py -c "Tsurumaru Tsuyoshi" \
  --reference-audio "result-voices/Tsurumaru Tsuyoshi/0039_snd_voi_home_107301_cue0007_voice90007.wav" \
  --characters-dir audio-reviews/manual-choice
```

命令行的 `--reference-audio` 优先级最高，只对本次构建生效。

试听后确定长期采用某条录音时，将角色目录名、源录音的相对路径、录音与日文转写的 SHA-256 保存到语音库旁的 `<语音库目录名>.selections.json`。本项目的 `result-voices.selections.json` 记录了东海帝王和目白麦昆的参考。普通构建会核对角色、文件内容和音频质量，报告以 `selection_mode=curated` 标记这项决定。指定素材缺失、内容变化或不再合格时，构建会在改写该角色前报错。

`scripts/calibrate_torch_pitch.py` 仅保留为旧版 Torch/librosa 对比诊断，已补上正确采样率和 WAV 支持，其阈值不再用于当前构建，也不能作为克隆质量的验证。
