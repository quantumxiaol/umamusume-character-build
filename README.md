# umamusume-character-build

用于把上游项目产出的 `prompt`、`voice` 与可选 `image` 数据，构建成 `umamusume-agent` 可直接消费的角色卡目录（`characters/<character_slug>/`）。

## 前置数据来源

本项目**不负责抓取原始数据**，依赖以下两个上游项目先产出结果文件：

1. `umamusume-agent-prompt`
2. `umamusume-voice-data`

构建前请保证当前仓库根目录已有：

- `result-prompts/`：来自 `umamusume-agent-prompt` 的角色提示词结果（如 `Admire_Vega.md`）
- `result-voices/`：来自 `umamusume-voice-data` 的角色语音结果（如 `Admire Vega/*.mp3 + *_jp.txt + *_zh.txt`，或 `*.wav + 同名 .txt`）
- `result-images/`：可选，角色图片结果（如 `Admire Vega/Jsf_103301.png + Zf_103301.png`）
- `umamusume_characters.json`：角色索引，同时支持旧版“中文名 -> 英文名”字典与 schema-v2 `characters[]` 格式
- `character_name_overrides.json`：可选的“中文名 -> 英文名”人工覆盖，优先级高于角色索引

## 输出目录

构建输出到 `characters/`，并保持角色目录结构不变：

```text
characters/<character_slug>/
├── config.json
├── prompt.md
├── reference.mp3
├── reference_jp.txt
├── reference_zh.txt
├── JSF_<character-name>.png
├── JSF_2_<character-name>.png
├── JSF_3_<character-name>.png
└── ZF_<character-name>.png
```

## 安装依赖

```bash
uv sync
```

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

- 音频筛选目标是给 Index TTS / Qwen3-TTS 等做音色克隆的单条高质量参考音频，默认要求总时长和有效语音时长都在 6-30 秒内，并过滤静音过多或中间空白过长的音频。
- 语音时长和停顿优先使用 Silero VAD 估计；不可用时回退到幅度切分。排序会额外惩罚感叹、笑声、唱腔符号、长音拖音、结巴和过快/过慢语速，优先选择普通说话风格。
- 可通过 `.env` 指定音频分析设备：`device=cpu` / `device=mps` / `device=cuda`（不可用时自动回退 CPU）。
- 当 `device` 为 `mps/cuda` 时，音频分析会启用 Torch 路径，并使用校准后的 Torch 音高阈值。
- 候选音频会先做全局质量分析，再按**每个角色**的候选分布自适应阈值（避免低沉声线被全局阈值误伤）。
- 构建以 `result-prompts/` 为主：只要 prompt 存在，就会构建角色目录。
- 如果 `result-voices/` 中缺少该角色音频（或音频全不合格），也会继续构建，并在 `voice_config` 写入 `"no_voice": "true"`。
- 语音文本优先读取 `音频名_jp.txt` / `音频名_zh.txt`；若只有 `音频名.txt`，会按日语参考文本写入 `reference_jp.txt`，并生成空的 `reference_zh.txt`。
- 角色名优先通过 `result-prompts/*.md` 与 `result-voices/<角色英文名>/` 自动匹配。
- `umamusume_characters.json` 只用于角色名与元数据映射，不决定构建角色列表；角色列表来自 `result-prompts/`。新版 schema-v2 会读取 `characters[].name_cn/name_en/name_ja/wiki_title`，旧版扁平字典仍然兼容。可用 `--character-map-path` 指定其他索引文件。
- 若存在 `character_name_overrides.json`，其“中文名 -> 英文名”记录会覆盖索引中同一英文名的中文名；可用 `--name-overrides` 指定其他文件。英文名匹配会忽略空格、点号与撇号，例如 `Curren Bouquetdor` 可匹配索引中的 `Curren Bouquetd'or`，但输出目录仍保留 prompt 的稳定英文名。
- 可通过 `--include-images` 打包 `result-images/<角色英文名>/` 下的 `Jsf_*` 与 `Zf_*` 图片到角色目录（保留原始图片扩展名）。`Jsf_*01` 会命名为 `JSF_<角色英文名连字符>.png`，`Jsf_*02` / `Jsf_*03` 依次命名为 `JSF_2_<角色英文名连字符>.png` / `JSF_3_<角色英文名连字符>.png`；`Zf_*` 仍命名为 `ZF_<角色英文名连字符>.png`。
- 可通过 `--images-only` 给 `characters/` 中已构建的角色补充图片，不会重建 prompt 或重新筛选音频。

## Torch 阈值校准

可用脚本重新校准 Torch 音高阈值（以 librosa 基线为教师，默认使用 `balanced` 目标）：

```bash
uv run python scripts/calibrate_torch_pitch.py --sample-size 300 --objective balanced
```

当前默认 Torch 阈值（`src/umamusume_character_build/quality_filter.py`，作为全局基线）：

- `torch_min_f0_std = 54`
- `torch_max_pitch_range = 308`
