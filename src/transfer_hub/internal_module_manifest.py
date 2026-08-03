from __future__ import annotations

from .core.internal_modules import (
    InternalModuleContract,
    ModuleDependency,
    ModuleRelation,
    ModuleVerification,
)
from .application.localization import LocalizationApplication
from .application.quality_assurance import LocalizationQualityApplication
from .dubbing.semantic_speech import SEMANTIC_SEGMENTATION_MODULE_VERSION
from .runtime.module_catalog import InternalModuleCatalog


SEMANTIC_SEGMENTATION_MODULE_ID = "localization.semantic-segmentation"
LOCALIZATION_SOURCE_INPUT_MODULE_ID = "localization.source-input"
LOCALIZATION_RUN_CONTROLLER_MODULE_ID = "localization.run-controller"
YOUTOME_ENGINE_MODULE_ID = "localization.engine.youtome"
YOUDUB_ENGINE_MODULE_ID = "localization.engine.youdub"
LOCALIZATION_QUALITY_MODULE_ID = "quality.localization"
MODULE_REGRESSION_MODULE_ID = "quality.module-regression"


_CAPABILITY_GUIDE: dict[str, dict[str, object]] = {
    "content.intelligence": {
        "can": ("读取完整内容上下文，生成中文标题与内容摘要", "为封面和简介提供可追溯的语义素材"),
        "cannot": ("不能修改源视频或源标题", "不能决定视频是否发布"),
        "verify": "核对分析回执、输入字幕哈希与候选智能产物",
        "success": "上下文哈希一致，中文标题和语义素材均非空",
        "evidence": "candidate intelligence receipt + metadata.intelligence",
    },
    "cover.production": {
        "can": ("根据最终中文标题和内容语义生成封面", "保存清底、排版和最终封面产物"),
        "cannot": ("不能改写视频标题", "不能绕过封面审批或发布门禁"),
        "verify": "检查最终封面尺寸、文件哈希和封面生成回执",
        "success": "封面文件存在、尺寸正确且与当前标题指纹匹配",
        "evidence": "cover artifact + cover production receipt",
    },
    "candidate.preparation": {
        "can": ("组织候选去重、内容理解和生产前准备", "冻结可进入选题的候选快照"),
        "cannot": ("不能替代选题评分", "不能为无授权候选放行"),
        "verify": "核对候选状态、去重证据和准备阶段回执",
        "success": "候选满足准备契约且所有必需回执可追溯",
        "evidence": "prepared candidate snapshot + stage receipts",
    },
    "topic.selection": {
        "can": ("冻结并评分 20+10 同主题候选批次", "提交最高分候选并按规则自动关注新博主"),
        "cannot": ("不能制作视频内容", "不能绕过 B 站去重与授权资格"),
        "verify": "复算批次规模、评分版本和赢家提交记录",
        "success": "批次候选唯一、数量正确且赢家来自冻结评分结果",
        "evidence": "selection batch + candidate selection scores",
    },
    "localization.subtitle-translation": {
        "can": ("把源字幕翻译为中文并保留全局语义", "并行处理字幕批次并合并为单一主字幕"),
        "cannot": ("不能生成配音", "不能把雷达展示标题带入制作链路"),
        "verify": "检查源字幕哈希、翻译批次回执和合并后文本守恒",
        "success": "所有有效 cue 被消费一次且目标字幕可解析",
        "evidence": "translation plan + target subtitle + translation receipt",
    },
    LOCALIZATION_SOURCE_INPUT_MODULE_ID: {
        "can": ("获取源视频与源语言字幕并冻结输入指纹", "在无字幕时记录可解释的旁路路线"),
        "cannot": ("不能翻译字幕", "不能选择或发布视频"),
        "verify": "核对源地址、媒体哈希、字幕轨语言和下载回执",
        "success": "输入媒体可读取，字幕或无字幕旁路证据完整",
        "evidence": "source input receipt + source media/subtitle hashes",
    },
    SEMANTIC_SEGMENTATION_MODULE_ID: {
        "can": ("把冻结中文字幕切分为可配音的语义单元", "给出句子归属、时间窗和连续关系"),
        "cannot": ("不能改写字幕语义", "不能生成或裁剪音频"),
        "verify": "按 cue 顺序重组语义单元并检查文本守恒与边界安全",
        "success": "无丢字、重字、乱序或单词内部断裂",
        "evidence": "semantic speech plan + frozen subtitle hash",
    },
    "localization.audio-separation": {
        "can": ("从源视频分离并保留背景音轨", "记录模型、预设和输入输出时长"),
        "cannot": ("不能合成中文人声", "不能修改字幕或语义计划"),
        "verify": "比较源音频与背景音轨时长、非静音状态和回执哈希",
        "success": "背景音轨有效且时长在允许误差内",
        "evidence": "background audio + separation receipt",
    },
    "localization.dubbing": {
        "can": ("根据语义计划生成中文配音", "保存句子计划、发音计划、音频和连续性证据"),
        "cannot": ("不能改写中文字幕含义", "不能自行放宽时间轴质量标准"),
        "verify": "核对文本守恒、句子覆盖、声学连续性和音频时长",
        "success": "全部句子通过验证且无语义或时间轴违规",
        "evidence": "dubbing run receipt + VoxCPM validation + TTS audio",
    },
    "localization.render": {
        "can": ("把配音、背景音和字幕合成为最终本地化视频", "保持画面并输出可发布媒体"),
        "cannot": ("不能重新翻译字幕", "不能决定成片是否通过最终质检"),
        "verify": "使用媒体探针检查视频流、音频流、时长与文件哈希",
        "success": "最终视频可解码且音画时长符合渲染契约",
        "evidence": "final video + render receipt + media probe",
    },
    YOUTOME_ENGINE_MODULE_ID: {
        "can": ("通过统一接口完成端到端视频本地化", "冻结六个内部模块槽位及其版本"),
        "cannot": ("不能改变生产调度或发布策略", "不能复用其他引擎的不兼容检查点"),
        "verify": "核对引擎回执、模块锁指纹和六个内部模块版本",
        "success": "产物符合 VideoLocalizationEngine v1 且模块锁与运行记录一致",
        "evidence": "YouToMe engine receipt + module lock + localization artifacts",
    },
    YOUDUB_ENGINE_MODULE_ID: {
        "can": ("通过统一接口调用独立 YouDub 本地化实现", "输出与 YouToMe 兼容的标准产物清单"),
        "cannot": ("不能读取 YouToMe 的内部检查点", "不能暴露 YouDub 内部实现为本项目子模块"),
        "verify": "执行机器接口预检并核对标准化引擎回执与产物 Schema",
        "success": "YouDub 进程可用且结果满足 VideoLocalizationEngine v1",
        "evidence": "YouDub machine receipt + normalized artifact manifest",
    },
    LOCALIZATION_RUN_CONTROLLER_MODULE_ID: {
        "can": ("选择并冻结一个本地化引擎", "管理运行、检查点、产物版本和质量门禁生命周期"),
        "cannot": ("不能亲自翻译、配音或渲染", "不能在活动运行中切换引擎或模块版本"),
        "verify": "核对本地化运行记录、阶段顺序、产物清单与配置指纹",
        "success": "所选引擎、配置、质量门禁和输出均属于同一冻结运行",
        "evidence": "localization run + artifact versions + engine receipt",
    },
    LOCALIZATION_QUALITY_MODULE_ID: {
        "can": ("验证语义切分、配音、字幕、媒体和旁路证据", "生成可缓存、可追溯的候选级质量结论"),
        "cannot": ("不能修改失败产物来伪造通过", "不能接受未适配版本的语义切分输出"),
        "verify": "重新计算产物哈希并执行确定性语义与时间轴规则",
        "success": "所有必需产物存在且每项质量规则通过",
        "evidence": "quality report + artifact hashes + validation receipts",
    },
    "localization.audio-rework": {
        "can": ("复用字幕与背景音，仅重做失败的配音相关产物", "保留原有授权和成功阶段证据"),
        "cannot": ("不能重新选择视频", "不能覆盖不匹配输入哈希的旧产物"),
        "verify": "确认复用输入未变化，并重新执行配音与质检",
        "success": "返修输入哈希一致且新配音通过当前质检",
        "evidence": "audio rework receipt + quality report",
    },
    "localization.acceptance": {
        "can": ("运行本地化引擎验收矩阵", "记录引擎、配置和质量门禁的可比较报告"),
        "cannot": ("不能发布验收视频", "不能把一个引擎的结果冒充另一个引擎"),
        "verify": "核对每个验收样本的冻结引擎、产物和质量结果",
        "success": "规定数量的不同样本均满足验收标准",
        "evidence": "localization acceptance report",
    },
    "publication.bilibili": {
        "can": ("执行或规划 B 站投稿并保存 BV 号", "采集发布后的播放与互动快照"),
        "cannot": ("不能发布未授权或未通过质检的视频", "不能在远端结果未知时盲目重传"),
        "verify": "核对发布门禁、投稿回执、BV 号和远端对账状态",
        "success": "发布记录可由有效 BV 号恢复并与候选唯一绑定",
        "evidence": "publication receipt + BVID + remote reconciliation",
    },
    "production.candidate-dag": {
        "can": ("把单条候选生产物化为可恢复阶段 DAG", "根据依赖释放、阻断或恢复下游任务"),
        "cannot": ("不能跳过失败的上游阶段", "不能自行修改子模块业务产物"),
        "verify": "检查 DAG 边、阶段事件和完成证据的拓扑一致性",
        "success": "只有依赖成功的节点可运行且终态可解释",
        "evidence": "job dependencies + stage events + receipts",
    },
    "production.campaign": {
        "can": ("维持连续生产 WIP 并在缺位时补选", "协调选题批次和候选生产 DAG"),
        "cannot": ("不能占用 GPU 执行具体制作", "不能让队列突破配置上限"),
        "verify": "对账活动候选、预备窗口、发布数量和补位事件",
        "success": "WIP 与队列上限满足配置且候选来源不重复",
        "evidence": "campaign progress + child job graph",
    },
    "production.fault-recovery": {
        "can": ("把中途失败候选归档到故障库", "保留阶段证据并支持最小节点恢复"),
        "cannot": ("不能删除成功产物", "不能把确定性故障当作成功"),
        "verify": "检查故障分类、首个失败节点和保留产物清单",
        "success": "故障记录可追溯且候选不再占用生产队列",
        "evidence": "fault record + stage receipts + artifact inventory",
    },
    MODULE_REGRESSION_MODULE_ID: {
        "can": ("把生产故障冻结为版本化黄金样例", "隔离回放单个模块并保存逐例证据"),
        "cannot": ("不能修改生产候选状态", "不能把生产重试或发布动作伪装成回归测试"),
        "verify": "核对黄金输入清单、模块版本、隔离目录和逐例运行回执",
        "success": "每个样例只触达指定模块，结果可由 Agent 契约稳定复现",
        "evidence": "golden suite manifest + module regression run receipt",
    },
    "feedback.strategy": {
        "can": ("分析发布反馈并生成待审策略建议", "编译、版本化和回滚评分策略"),
        "cannot": ("不能直接修改视频内容", "不能绕过人工审阅自动应用高风险调权"),
        "verify": "核对冻结数据集、分析版本、建议依据和策略审阅记录",
        "success": "每项建议可追溯到有效数据且满足调权护栏",
        "evidence": "feedback analysis + strategy review + profile version",
    },
    "runtime.task-catalog": {
        "can": ("把持久任务类型映射到明确处理器", "装配发现、本地化、生产和反馈任务入口"),
        "cannot": ("不能执行业务规则本身", "不能动态加载未登记代码"),
        "verify": "检查任务类型唯一性、处理器覆盖和模块依赖状态",
        "success": "所有生产任务均有唯一处理器且依赖图无冲突",
        "evidence": "task handler map + internal module report",
    },
}


def build_internal_module_catalog() -> InternalModuleCatalog:
    """Declare every installed in-process module and its exact wiring."""

    return InternalModuleCatalog(
        (
            _module(
                "content.intelligence",
                "1.0.0",
                "内容理解",
                "intelligence",
                "content-intelligence",
                outputs={"candidate-intelligence": "1.0.0"},
                description="生成中文标题、简介与封面语义素材。",
            ),
            _module(
                "cover.production",
                "1.0.0",
                "封面制作",
                "production",
                "cover-production",
                inputs={"candidate-intelligence": "1.0.0"},
                outputs={"cover-artifact": "1.0.0"},
                dependencies=(
                    _depends(
                        "content.intelligence",
                        "1.0.0",
                        "封面提示词取自内容理解输出",
                    ),
                ),
            ),
            _module(
                "candidate.preparation",
                "1.0.0",
                "候选准备",
                "selection",
                "candidate-preparation",
                outputs={"prepared-candidate": "1.0.0"},
                dependencies=(
                    _depends(
                        "content.intelligence",
                        "1.0.0",
                        "候选准备调度内容理解并冻结其产物",
                    ),
                ),
            ),
            _module(
                "topic.selection",
                "1.0.0",
                "选题批次",
                "selection",
                "topic-selection",
                inputs={"prepared-candidate": "1.0.0"},
                outputs={"selection-batch": "1.0.0"},
                dependencies=(
                    _depends(
                        "candidate.preparation",
                        "1.0.0",
                        "评分只接收完成准备的候选快照",
                    ),
                ),
            ),
            _module(
                LOCALIZATION_SOURCE_INPUT_MODULE_ID,
                "1.0.0",
                "源输入获取",
                "localization",
                "localization-source-input",
                outputs={"source-input": "1.0.0"},
                parent_module_id=YOUTOME_ENGINE_MODULE_ID,
            ),
            _module(
                "localization.subtitle-translation",
                "1.0.0",
                "字幕翻译",
                "localization",
                "subtitle-translation",
                inputs={"source-subtitle": "1.0.0"},
                outputs={"target-subtitle": "1.0.0"},
                parent_module_id=YOUTOME_ENGINE_MODULE_ID,
            ),
            _module(
                SEMANTIC_SEGMENTATION_MODULE_ID,
                SEMANTIC_SEGMENTATION_MODULE_VERSION,
                "语义切分",
                "localization",
                "semantic-segmentation",
                inputs={"target-subtitle": "1.0.0"},
                outputs={"semantic-speech-plan": "1.0.0"},
                parent_module_id=YOUTOME_ENGINE_MODULE_ID,
                dependencies=(
                    _depends(
                        "localization.subtitle-translation",
                        "1.0.0",
                        "语义切分以冻结后的中文字幕为唯一文本源",
                    ),
                ),
            ),
            _module(
                "localization.audio-separation",
                "1.0.0",
                "音频分离",
                "localization",
                "audio-separation",
                outputs={"background-audio": "1.0.0"},
                parent_module_id=YOUTOME_ENGINE_MODULE_ID,
            ),
            _module(
                "localization.dubbing",
                "2.1.0",
                "中文配音",
                "localization",
                "dubbing-synthesis",
                inputs={"semantic-speech-plan": "1.0.0"},
                outputs={"dubbing-run": "2.1.0"},
                parent_module_id=YOUTOME_ENGINE_MODULE_ID,
                dependencies=(
                    _depends(
                        SEMANTIC_SEGMENTATION_MODULE_ID,
                        "1.0.0",
                        "配音句子和时间窗由语义切分计划冻结",
                    ),
                ),
            ),
            _module(
                "localization.render",
                "1.0.0",
                "本地化渲染",
                "localization",
                "localized-render",
                inputs={"dubbing-run": "2.1.0"},
                outputs={"localized-video": "1.0.0"},
                parent_module_id=YOUTOME_ENGINE_MODULE_ID,
                dependencies=(
                    _depends(
                        "localization.dubbing",
                        "2.1.0",
                        "渲染消费配音模块的冻结音轨与字幕时间轴",
                    ),
                ),
            ),
            _module(
                YOUTOME_ENGINE_MODULE_ID,
                "1.0.0",
                "YouToMe 本地化引擎",
                "localization-engine",
                "video-localization-engine",
                inputs={"localization-request": "1.0.0"},
                outputs={"localization-result": "1.0.0"},
                dependencies=(
                    _depends(LOCALIZATION_SOURCE_INPUT_MODULE_ID, "1.0.0", "引擎冻结源媒体与字幕输入"),
                    _depends("localization.subtitle-translation", "1.0.0", "引擎冻结字幕翻译实现"),
                    _depends(SEMANTIC_SEGMENTATION_MODULE_ID, "1.0.0", "引擎冻结语义切分规则"),
                    _depends("localization.audio-separation", "1.0.0", "引擎冻结音频分离实现"),
                    _depends("localization.dubbing", "2.1.0", "引擎冻结配音实现与产物契约"),
                    _depends("localization.render", "1.0.0", "引擎冻结最终渲染实现"),
                ),
                module_kind="engine",
                provider_id="youtome",
                relations=(
                    _relates("implements", LOCALIZATION_RUN_CONTROLLER_MODULE_ID, "实现运行控制器消费的本地化引擎接口"),
                    _relates("contains", LOCALIZATION_SOURCE_INPUT_MODULE_ID, "YouToMe 内部源输入槽位"),
                    _relates("contains", "localization.subtitle-translation", "YouToMe 内部字幕翻译槽位"),
                    _relates("contains", SEMANTIC_SEGMENTATION_MODULE_ID, "YouToMe 内部语义切分槽位"),
                    _relates("contains", "localization.audio-separation", "YouToMe 内部音频分离槽位"),
                    _relates("contains", "localization.dubbing", "YouToMe 内部配音槽位"),
                    _relates("contains", "localization.render", "YouToMe 内部渲染槽位"),
                ),
                description="本项目自有、内部模块可替换的端到端本地化引擎。",
            ),
            _module(
                YOUDUB_ENGINE_MODULE_ID,
                "1.0.0",
                "YouDub 本地化引擎",
                "localization-engine",
                "video-localization-engine",
                inputs={"localization-request": "1.0.0"},
                outputs={"localization-result": "1.0.0"},
                module_kind="engine",
                provider_id="youdub",
                relations=(
                    _relates("implements", LOCALIZATION_RUN_CONTROLLER_MODULE_ID, "实现运行控制器消费的本地化引擎接口"),
                ),
                description="外部 YouDub 实现，经机器接口适配为统一本地化引擎。",
            ),
            _module(
                LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
                LocalizationApplication.MODULE_VERSION,
                "本地化运行控制器",
                "localization",
                "localization-run-controller",
                inputs={"approved-candidate": "1.0.0"},
                outputs={"localization-result": "1.0.0"},
                module_kind="orchestrator",
                relations=(
                    _relates("selects", YOUTOME_ENGINE_MODULE_ID, "每次运行冻结一个 YouToMe 实现"),
                    _relates("selects", YOUDUB_ENGINE_MODULE_ID, "每次运行冻结一个 YouDub 实现"),
                ),
                description="管理一次可恢复本地化运行，不实现翻译、配音或渲染。",
            ),
            _module(
                LOCALIZATION_QUALITY_MODULE_ID,
                LocalizationQualityApplication.MODULE_VERSION,
                "本地化质检",
                "quality",
                "localization-quality-gate",
                inputs={"localization-result": "1.0.0"},
                outputs={"quality-report": "1.0.0"},
                dependencies=(
                    _depends(
                        LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
                        "1.0.0",
                        "质检读取本地化运行控制器冻结的产物清单",
                    ),
                    _depends(
                        SEMANTIC_SEGMENTATION_MODULE_ID,
                        "1.0.0",
                        "语义连续性规则与该版切分输出严格绑定",
                    ),
                    _depends(
                        "localization.dubbing",
                        "2.1.0",
                        "时间轴与文本守恒规则对应此版配音证据",
                    ),
                ),
                module_kind="quality-gate",
            ),
            _module(
                "localization.audio-rework",
                "1.0.0",
                "配音返修",
                "localization",
                "audio-rework",
                inputs={"localization-result": "1.0.0"},
                outputs={"dubbing-run": "2.1.0"},
                dependencies=(
                    _depends(
                        "localization.dubbing",
                        "2.1.0",
                        "返修复用配音模块的句子计划与生成证据",
                    ),
                    _depends(
                        LOCALIZATION_QUALITY_MODULE_ID,
                        "1.0.0",
                        "返修结束后按同版规则重新质检",
                    ),
                ),
            ),
            _module(
                "localization.acceptance",
                "1.0.0",
                "本地化验收",
                "quality",
                "localization-acceptance",
                inputs={"localization-result": "1.0.0"},
                outputs={"acceptance-report": "1.0.0"},
                dependencies=(
                    _depends(
                        LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
                        "1.0.0",
                        "验收运行冻结本地化引擎结果",
                    ),
                    _depends(
                        LOCALIZATION_QUALITY_MODULE_ID,
                        "1.0.0",
                        "验收矩阵以正式质检结论为准",
                    ),
                ),
            ),
            _module(
                "publication.bilibili",
                "1.0.0",
                "B站发布链路",
                "publication",
                "publication-lifecycle",
                inputs={
                    "localized-video": "1.0.0",
                    "quality-report": "1.0.0",
                },
                outputs={"publication-record": "1.0.0"},
                dependencies=(
                    _depends(
                        LOCALIZATION_QUALITY_MODULE_ID,
                        "1.0.0",
                        "仅发布通过本地化质检的产物",
                    ),
                    _depends(
                        "cover.production",
                        "1.0.0",
                        "发布需要匹配的封面产物",
                    ),
                ),
            ),
            _module(
                "production.candidate-dag",
                "1.0.0",
                "候选生产 DAG",
                "orchestration",
                "candidate-production-dag",
                inputs={"prepared-candidate": "1.0.0"},
                outputs={"publication-record": "1.0.0"},
                dependencies=(
                    _depends(
                        LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
                        "1.0.0",
                        "候选 DAG 物化本地化阶段",
                    ),
                    _depends(
                        LOCALIZATION_QUALITY_MODULE_ID,
                        "1.0.0",
                        "候选 DAG 只释放通过质检的发布阶段",
                    ),
                    _depends(
                        "publication.bilibili",
                        "1.0.0",
                        "候选 DAG 以发布记录作为完成证据",
                    ),
                ),
                module_kind="orchestrator",
                relations=(
                    _relates(
                        "orchestrates",
                        LOCALIZATION_RUN_CONTROLLER_MODULE_ID,
                        "单视频 DAG 调用本地化运行控制器",
                    ),
                ),
            ),
            _module(
                "production.campaign",
                "1.0.0",
                "连续生产调度",
                "orchestration",
                "production-campaign",
                inputs={"selection-batch": "1.0.0"},
                outputs={"campaign-progress": "1.0.0"},
                dependencies=(
                    _depends(
                        "topic.selection",
                        "1.0.0",
                        "连续生产从冻结选题批次补充 WIP",
                    ),
                    _depends(
                        "production.candidate-dag",
                        "1.0.0",
                        "每个入选候选由独立生产 DAG 执行",
                    ),
                ),
                module_kind="orchestrator",
                relations=(
                    _relates(
                        "orchestrates",
                        "production.candidate-dag",
                        "连续生产调度多个单视频生产 DAG",
                    ),
                ),
            ),
            _module(
                "production.fault-recovery",
                "1.0.0",
                "故障归档与恢复",
                "orchestration",
                "fault-recovery",
                inputs={"campaign-progress": "1.0.0"},
                outputs={"fault-record": "1.0.0"},
                dependencies=(
                    _depends(
                        "production.candidate-dag",
                        "1.0.0",
                        "故障记录绑定生产 DAG 的阶段与产物证据",
                    ),
                ),
                module_kind="orchestrator",
            ),
            _module(
                MODULE_REGRESSION_MODULE_ID,
                "1.0.0",
                "故障样本模块回归",
                "quality",
                "fault-golden-regression",
                inputs={"fault-record": "1.0.0"},
                outputs={"module-regression-report": "1.0.0"},
                dependencies=(
                    _depends(
                        "production.fault-recovery",
                        "1.0.0",
                        "黄金样例从不可变的故障快照构建",
                    ),
                ),
                module_kind="evaluator",
            ),
            _module(
                "feedback.strategy",
                "1.0.0",
                "反馈分析与调权",
                "feedback",
                "feedback-strategy",
                inputs={"publication-record": "1.0.0"},
                outputs={"strategy-review": "1.0.0"},
                dependencies=(
                    _depends(
                        "publication.bilibili",
                        "1.0.0",
                        "反馈样本必须绑定可追溯的发布记录",
                    ),
                ),
            ),
            _module(
                "runtime.task-catalog",
                "1.0.0",
                "持久任务目录",
                "runtime",
                "task-catalog",
                inputs={"campaign-progress": "1.0.0"},
                outputs={"task-handler-map": "1.0.0"},
                dependencies=(
                    _depends(
                        "production.campaign",
                        "1.0.0",
                        "任务目录注册连续生产处理器",
                    ),
                    _depends(
                        "production.fault-recovery",
                        "1.0.0",
                        "任务目录注册故障恢复处理器",
                    ),
                    _depends(
                        MODULE_REGRESSION_MODULE_ID,
                        "1.0.0",
                        "任务目录注册隔离模块回归处理器",
                    ),
                    _depends(
                        "feedback.strategy",
                        "1.0.0",
                        "任务目录注册反馈分析处理器",
                    ),
                ),
            ),
        )
    )


def _module(
    module_id: str,
    version: str,
    display_name: str,
    category: str,
    interface_id: str,
    *,
    inputs: dict[str, str] | None = None,
    outputs: dict[str, str] | None = None,
    dependencies: tuple[ModuleDependency, ...] = (),
    module_kind: str = "processor",
    parent_module_id: str = "",
    relations: tuple[ModuleRelation, ...] = (),
    provider_id: str = "",
    description: str = "",
) -> InternalModuleContract:
    guide = _CAPABILITY_GUIDE[module_id]
    return InternalModuleContract(
        module_id=module_id,
        version=version,
        display_name=display_name,
        category=category,
        interface_id=interface_id,
        interface_version="1.0.0",
        input_contracts=inputs or {},
        output_contracts=outputs or {},
        dependencies=dependencies,
        module_kind=module_kind,
        parent_module_id=parent_module_id,
        relations=relations,
        provider_id=provider_id,
        description=description,
        responsibilities=tuple(guide["can"]),
        non_responsibilities=tuple(guide["cannot"]),
        verification=(
            ModuleVerification(
                check_id="capability-contract",
                method=str(guide["verify"]),
                success_criteria=str(guide["success"]),
                evidence=str(guide["evidence"]),
            ),
        ),
    )


def _depends(module_id: str, version: str, reason: str) -> ModuleDependency:
    return ModuleDependency(module_id=module_id, version=version, reason=reason)


def _relates(
    relation_type: str, module_id: str, reason: str
) -> ModuleRelation:
    return ModuleRelation(
        relation_type=relation_type,
        module_id=module_id,
        reason=reason,
    )
