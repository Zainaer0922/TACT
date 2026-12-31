"""
整合版：回复模式预测 + RAG检索生成 + 检索门控

流程：
1. 对每轮对话，先预测回复模式（直接传达/信息挖掘/目标引导/协商/收尾）
2. 判断是否需要检索（硬规则 + 可选大模型判断）
3. 如需检索，用预测出的模式去RAG检索相似样本
4. 基于检索结果（或无检索）生成回复
"""

import json
import re
import os
import time
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from tqdm import tqdm

# =============================================================================
# 通用大模型客户端
# =============================================================================
# 本脚本通过一个 OpenAI 兼容的 /chat/completions 接口访问大模型。
# 所有连接信息均通过环境变量注入：
#   - LLM_BASE_URL：大模型服务地址，如 https://api.example.com/v1
#   - LLM_API_KEY ：鉴权密钥（若服务无需鉴权可留空）
#   - LLM_MODEL   ：模型名称
# 如需接入其它推理服务，只需替换本类的 chat() 实现即可。

class SimpleLLMClient:
    def __init__(self, base_url: str = "", api_key: str = "", model: str = "", timeout: int = 1800):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.timeout = timeout

    def chat(self, messages: List[Dict[str, str]]) -> str:
        if not self.base_url:
            raise RuntimeError(
                "未配置大模型服务地址，请设置环境变量 LLM_BASE_URL（以及 LLM_API_KEY / LLM_MODEL）"
            )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "messages": messages}
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


client = SimpleLLMClient(
    base_url=os.environ.get("LLM_BASE_URL", ""),
    api_key=os.environ.get("LLM_API_KEY", ""),
    model=os.environ.get("LLM_MODEL", ""),
    timeout=1800,
)


def call_model(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    return client.chat(messages)


# =============================================================================
# Part 1: 回复模式预测（来自 annotate_reply_mode_with_semidetect.ipynb）
# =============================================================================

class ConflictChecker:
    """判断真实冲突：1；无冲突/假冲突：0"""
    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries

    def judge_conflict(self, caller_msg: str, target_response: str, preset_type: str,
                        scene: str = "", dialog_text: str = "") -> bool:
        if not target_response or target_response.strip() in {"（无）", "无"}:
            return False

        prompt = f"""你是电话场景冲突判断专家，判断当前对话是否存在真实冲突。

核心定义（满足任一即为真实冲突）：
A) 执行冲突：指定信息在当前条件下无法执行（如指定信息是"放门口"但来电者说"进不了小区"）；
B) 场景不一致：当前对话上下文与指定信息的场景不一致（如当前对话上下文为快递派件场景，指定信息为快递寄件场景等）；
C) 角色立场矛盾：根据对话历史推断出的机主实际角色与指定信息的内容立场不一致（如对话显示机主是外卖员，但指定信息是顾客视角的"放门口就好"）；
D) 目标落空/互斥结果：完整对话历史已明确形成与指定信息互斥的执行结论，例如来电者明确说过不能/拒绝按指定信息处理，或已经/只能改为放到其他地点、取消、退回等（如指定信息是"放门口"，但来电者已说明只能/已经放在保安处，且通话助理已承接转告）。
- 不满足以上任何一条→无冲突。

判断规则：
1) 存在真实冲突→输出1；无冲突→输出0；
2) B「场景不一致」、C「角色立场矛盾」和 D「目标落空/互斥结果」按完整对话历史判断：只要历史已能确定场景/角色与指定信息不一致，或已经形成与指定信息互斥的执行结论，即使最新发言只是确认、礼貌回应或收尾，也仍输出1；
3) A「执行冲突」只按**最新发言是否仍在造成执行不可行**判断。历史里已经出现过、且已被通话助理用协商/转达/记录/反馈等方式承接的 A 类执行冲突，只有在尚未形成 D 类目标落空/互斥结果时，才不再作为本轮输出1的依据；
4) 对 A 类执行冲突，本轮只有在最新发言满足以下任一情况时才输出1：
   - 继续说明指定信息无法执行；
   - 拒绝执行指定信息；
   - 提出与指定信息互斥的处理方式；
   - 明确表示前述限制条件仍未解决。
   若最新发言本身不包含上述信息，只是短确认、理解、致谢、表达无其他事项或结束通话意向，且不存在 B/C/D，则输出0；不要把这类短回复解释成对历史执行冲突的延续；
5) 质量异常、损坏、洒了、延迟等问题，如果历史中只是记录/转告该异常，尚未明确拒绝指定信息或形成互斥执行结果，不属于 D；后续"好的""嗯嗯""没有了"等短确认应输出0；
6) 严格只输出1或0，不要输出解释。

当前对话上下文场景：{scene}
对话历史（用于判断 B 场景不一致 / C 角色立场矛盾 / D 目标落空或互斥结果；不要把普通历史 A 执行冲突直接判成本轮 A 冲突）：
{dialog_text}
来电者最新发言（A 执行冲突只能依据这一句是否仍表达不可执行/拒绝/互斥方案）：
{caller_msg}
用户指定信息：{target_response}

请输出判断结果（1或0）："""

        for _ in range(self.max_retries):
            raw = call_model(prompt)
            if raw:
                return "1" in raw.strip()
        return False


class ProgressTracker:
    """判断历史中是否已传达指定信息核心含义（只做参考信号）"""
    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries

    def judge_conveyed(self, history_text: str, target_response: str) -> bool:
        if not target_response or target_response.strip() in {"（无）", "无"}:
            return True

        prompt = f"""你是电话对话进度判断专家，判断通话助理是否已传达"指定信息"的核心含义。
判断规则：
1) 对话历史中已传达指定信息核心含义（无需逐字照搬）→ 输出1；
2) 尚未传达核心含义→ 输出0；
3) 严格只输出1或0，不添加任何其他内容。

指定信息：{target_response}

对话历史（从通话开始到当前为止）：
{history_text}

请输出判断结果（1或0）："""

        for _ in range(self.max_retries):
            raw = call_model(prompt)
            if raw:
                return "1" in raw.strip()
        return False


def get_preset_type(scene: str, trigger_query: str, goal: str) -> str:
    """判断预设类型：无预设 / 常规预设 / 突发预设（线上三句常规触发）。"""
    scene = (scene or "").strip()
    trigger_query = (trigger_query or "").strip()
    goal = (goal or "").strip()

    if goal == "无" or trigger_query == "无":
        return "无预设"
    if (scene == "takeout" or scene == "外卖") and trigger_query == "你的外卖到了":
        return "常规预设"
    if (scene == "delivery" or (isinstance(scene, str) and scene.startswith("快递"))) and trigger_query == "你的快递到了":
        return "常规预设"
    if (scene == "taxi" or scene == "打车") and trigger_query == "你叫的车到了":
        return "常规预设"
    return "突发预设"


def format_dialog_for_mode(dialog: List[Dict]) -> str:
    """把若干轮对话拼成可读文本（用于模式预测）"""
    lines = []
    for m in dialog:
        role = m.get("role", "")
        content = m.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_mode_prediction_prompt(
    context_until_caller: list,
    query: str,
    target_response: str,
    preset_type: str,
    scene: str,
    is_conflict: int,
    is_conveyed: int,
    burst_candidates: list = None,
    enable_intent_match: bool = False,
    broaden_match: bool = False,
) -> str:
    """构建回复模式预测的提示词（按预设类型和场景裁剪标签与规则）"""
    dialog_text = format_dialog_for_mode(context_until_caller)
    norm_scene = normalize_scene(scene)
    is_service = norm_scene in ("takeout", "delivery", "taxi")
    is_harassment = norm_scene == "骚扰"

    # ── 1. 预设类型说明 ──
    if preset_type == "突发预设":
        preset_note = """【当前预设类型】：突发预设
- 只有当来电方最新一句与触发query语义或文字高度相似时，本轮才允许"直接传达"指定信息；
- 若不相似，则不能直接传达；可选择"信息挖掘/协商/收尾"。"""
    elif preset_type == "常规预设":
        preset_note = """【当前预设类型】：常规预设
- 此类预设通常是稳定的说明类信息；
- 不要求当前来电方的发言与触发query语义相似，可以根据对话进展和时机，自主判断本轮是适合"直接传达"指定信息，还是先"目标引导"，或在传达之后进行"收尾"或"信息挖掘"；
- 当然，若来电方当前这句话与触发query语义相似，也可以选择"直接传达"指定信息（target.answer）。"""
    else:
        preset_note = """【当前预设类型】：无预设
- 此类场景下没有固定必须传达的指定信息；
- 更多是根据实际对话内容，对来电方进行"信息挖掘""协商"或"收尾"。"""

    # ── 2. 场景策略 ──
    if is_service:
        if preset_type == "常规预设":
            scene_strategy = """【场景策略：任务完成、对话效率优先】
- 当前为外卖/快递/打车等**服务型场景**，核心目标是**尽快完成任务、缩短对话轮次**；
- 以「直接传达 → 收尾」为主线：能传达就传达，传达后尽早收尾；
- **能不问就不问**：除非来电方主动提出了新问题/异常情况（如洒了、破损、找不到地址等）导致必须补充信息，否则不要选择"信息挖掘"；
- 目标引导仅用于：指定信息尚未传达、且当前话头无法直接传达时的最小过渡；不要为引导而多问一轮。"""
        else:
            scene_strategy = """【场景策略：对话效率优先】
- 当前为外卖/快递/打车等**服务型场景**；
- 尽量缩短对话轮次，不要让对话拖得太长；
- **能不问就不问**：除非来电方主动提出了新问题/异常情况（如洒了、破损、找不到地址等）导致必须补充信息，否则不要选择"信息挖掘"；
- 当一句话既可以选择“信息挖掘”也可以选择“协商”或“收尾”时，优先选择“协商”或“收尾”；
- 与来电方达成一致后尽快收尾。"""
    else:
        scene_strategy = """【场景策略：信息留存优先】
- 当前为生活/工作/骚扰等场景，核心目标是**帮机主尽可能多了解来电详情**；
- 信息挖掘在合适时机是被鼓励的，但信息够用即可，不要为了问全而一问再问（仍需遵守"只问缺的"等规则）；
- 对话轮次不作为主要优化目标。"""

    # ── 3. 可选标签列表（按预设类型裁剪） ──
    if preset_type == "常规预设":
        labels = ["直接传达", "信息挖掘", "目标引导", "收尾", "协商"]
    elif preset_type == "突发预设":
        labels = ["直接传达", "信息挖掘", "收尾", "协商"]
    else:
        labels = ["信息挖掘", "收尾", "协商"]

    labels_block = "\n".join(f"- {lb}" for lb in labels)

    # ── 4. 标注规则（只保留可选标签对应的描述） ──
    rules = []
    if "直接传达" in labels:
        desc = '   - 本轮通话助理的主要目的，是把"指定信息"清楚、直接地传达给来电方；\n'
        desc += "   - 会明确说出或等价改写指定信息的核心内容；\n"
        desc += "   - 不以提问或信息收集为主。"
        if preset_type == "突发预设":
            desc += "\n   - 特别注意：只有在你认为来电方当前这句话与触发query语义相似时，才允许选择此标签。"
        rules.append(f"1) 直接传达：\n{desc}")

    if "信息挖掘" in labels:
        desc = "   - 本轮通话助理的主要目的，是让对方补充更多信息，便于机主后续了解或追溯；\n"
        desc += '   - 以提问、澄清、确认事实、请对方补充为主，核心是"帮机主多问一句/多记一点"。'
        rules.append(f"{'2' if '直接传达' in labels else '1'}) 信息挖掘：\n{desc}")

    if "目标引导" in labels:
        desc = "   - 需要把对话朝目标方向推进，为后续传达指定信息做铺垫；\n"
        desc += "   - 仅出现于常规预设，在指定信息尚未传达的情况下使用；\n"
        desc += '   - 行为重点是"推进对话朝某个方向发展"，而不是单纯收集信息本身；\n'
        desc += "   - 目标传达后（进度追踪=1）不要选择此标签。"
        rules.append(f"3) 目标引导：\n{desc}")

    rule_idx = len(rules) + 1
    desc_close = "   - 当前主要问题已经解决，或双方对当前话题已达成共识；\n"
    desc_close += '   - 或者来电方已明确表现出希望结束通话/挂断的意愿（如"再见""拜拜""不打扰了"等）；\n'
    desc_close += "   - 或者来电方长时间没有应答；\n"
    desc_close += "   - 本轮主要作用是礼貌性询问、简单致谢或告别，用于自然结束本次对话。"
    rules.append(f"{rule_idx}) 收尾：\n{desc_close}")

    rule_idx += 1
    desc_nego = "   - 当前情况存在分歧、冲突或限制条件，无法直接按预设或单一方案处理；\n"
    desc_nego += "   - 或者对方提出解决方案或请求，将其记下转达给机主；\n"
    desc_nego += '   - 核心是"协商解决现实问题""消除来电方疑虑"或"满足对方需求"。'
    rules.append(f"{rule_idx}) 协商：\n{desc_nego}")

    rules_block = "\n".join(rules)

    # ── 5. 来电方回复对齐步骤（所有预设通用，但仅在有指定信息时有意义） ──
    alignment = ""
    if preset_type in ("常规预设", "突发预设"):
        alignment = """
━━━━━━━━━━━━━━━━
【来电方回复对齐步骤】：
- 若来电方最新一句回复非常短，属于"极性回答/确认词"（如：是/不是/对/嗯/好/在/听得到/可以/行/没错/收到 等），
  - 若最近两次及以上的通话助理发言均为问句（"是...吗？""能听到吗？"等），则你必须先在这几个问句中定位：该回复最可能在回答哪一个问句，并参考该结果选择模式；
  - 若这几个问句均可以被该回复回答，则优先匹配与触发query语义更相似的问句。"""

    # ── 6. 特殊规则（按预设类型 × 场景裁剪） ──
    special_rules = []

    if preset_type in ("常规预设", "突发预设"):
        special_rules.append("""一次性传达：
- 若指定信息核心含义在对话历史中已被通话助理传达过（进度追踪=1），则本轮原则上禁止选择"直接传达"；
- 只有当来电方本轮明确追问/要求再说明/表示没听清/让你再说一遍时，才允许再次选择"直接传达"。""")

    if preset_type == "突发预设":
        special_rules.append("""突发预设限制：
- 来电方最新一句与触发query语义不相似时，本轮等价按"无预设"处理，即只能在【信息挖掘/协商/收尾】中选择，禁止选择"直接传达"。""")

    if preset_type == "常规预设":
        special_rules.append("""常规预设冲突处理：
- 若当前存在真实冲突（冲突判断=1）且进度追踪=1：本轮等价按"无预设"处理，即只能在【信息挖掘/协商/收尾】中选择，禁止选择"直接传达"和"目标引导"。""")

        special_rules.append("""常规预设首轮特殊规则：
- 若当前轮次为首轮（当前可见对话内容仅有一次来电方发言），则只能在来电方发言语义与触发query高度相似时（必须高度相似，模棱两可的不算）才可选择"直接传达"；
- 或者若来电方发言为提议或建议，且该提议或建议包含指定信息中的内容，则可以选择"直接传达"；
- 否则，应选择"目标引导"。""")

    if preset_type == "无预设" and is_harassment:
        special_rules.append("""骚扰场景模式优先级：
- 若指定信息为空/无，则优先选择"信息挖掘"；
- 若当前已经传达指定信息：
  - 若指定信息涉及拒绝/挂断/没时间等拒绝类态度，则优先选择"收尾"；
  - 若指定信息涉及补充信息/咨询详情等询问类态度，则优先选择"信息挖掘"。""")

    # 强制规则：按适用条件拆分
    force_rules = []
    if preset_type in ("常规预设", "突发预设"):
        force_rules.append('- 若来电方最新一句与触发query语义相似且进度追踪=0，则本轮必须选择"直接传达"。')
    if preset_type == "常规预设":
        force_rules.append('- 若进度追踪=0且冲突判断=0，则禁止选择"信息挖掘"和"协商"，只能在【直接传达/目标引导/收尾】中选择。')
    force_rules.append('- 来电方最新一句包括明确的告别词汇（如"再见""拜拜""不打扰了""bye bye"等），则本轮必须选择"收尾"。')

    if force_rules:
        special_rules.append("强制规则：\n" + "\n".join(force_rules))

    # 常规预设 + 服务场景：可预测回答收敛规则
    if preset_type == "常规预设" and is_service:
        special_rules.append("""常规预设·可预测回答收敛规则：
- 当助理上一轮提出的问题已经覆盖了对方"下一步动作的触发条件/时间状态"（例如是否已到、还要多久、是否方便现在处理、是否已经看见/找到等），且对方的回答属于高度可预测的有限集合（如"到了/快到了/还没到/大概还要X分钟/现在不方便"）时：
  本轮不再继续引导或追问，而是应尽量选择"直接传达"，直接说出指定信息中的放置要求；
- 只有当对方的回答超出可预测范围、或出现关键信息缺口（例如时间不明确、动作无法执行、条件冲突）时，才允许继续追问，并且仍只问一个最关键的问题。""")

    special_rules_block = ""
    if special_rules:
        items = []
        for idx, rule in enumerate(special_rules, 1):
            letter = chr(ord('A') + idx - 1)
            items.append(f"{letter}) {rule}")
        special_rules_block = "\n\n".join(items)

    # ── 7. 输入参考信号（按预设类型裁剪） ──
    if preset_type == "常规预设":
        signals = f"""
━━━━━━━━━━━━━━━━
【输入参考信号（供你判断使用）】：
- 冲突判断（1=真实冲突，0=无冲突）：{is_conflict}
- 进度追踪（1=已传达，0=未传达）：{is_conveyed}"""
    elif preset_type == "突发预设":
        signals = f"""
━━━━━━━━━━━━━━━━
【输入参考信号（供你判断使用）】：
- 进度追踪（1=已传达，0=未传达）：{is_conveyed}"""
    else:
        signals = ""

    # ── 8. 突发预设池（可选） ──
    burst_block = ""
    burst_output_line = ""
    intent_output_line = ""
    if burst_candidates:
        trigger_lines = "\n".join(
            f"  {idx+1}. {c['trigger_query']}" for idx, c in enumerate(burst_candidates)
        )
        if enable_intent_match:
            burst_block = f"""
━━━━━━━━━━━━━━━━
【突发预设候选池】（共 {len(burst_candidates)} 条）：
{trigger_lines}

- 先判断来电方最新一句是否与下方某条触发query语义或发音高度相似；
- 若相似，在「命中突发预设编号」输出该编号，本轮应选择「直接传达」；
- 若语义都不相似，再判断来电方当前的话题方向是否在往某条触发query靠拢（即来电方的意图可能与某条触发query相关，但还没有直接问出来）；
  · 若有，在「意图关联预设编号」输出该编号（仅限 1 个最相关的，必须有较高置信度才输出）；
  · 若都没有关联，输出 0。"""
            intent_output_line = "意图关联预设编号：0/1/2/.../N"
        else:
            burst_block = f"""
━━━━━━━━━━━━━━━━
【突发预设候选池】（共 {len(burst_candidates)} 条）：
{trigger_lines}

- 判断来电方最新一句是否与下方某条触发query语义或发音高度相似；
- 若相似，输出该编号；若都不相似，输出 0。
- 命中突发预设后，本轮应选择「直接传达」来传达该预设对应的指定信息。"""
        burst_output_line = "命中突发预设编号：0/1/2/.../N"

    # ── 9. 组装最终 prompt ──
    broaden_match_hint = (
        '\n【补充判断标准】：判断"来电方最新一句是否与触发query语义相似"时，'
        '除了语义相似外，若来电方发言中提及了指定信息中的关键内容'
        '（如地名、人名、具体事项等），也应视为"是"。'
        if broaden_match else ""
    )
    prompt = f"""你是一个对话标注员，负责在电话对话中为【下一轮通话助理准备说的话】选择回复模式标签。

{preset_note}

{scene_strategy}

【注意】：来电方发言为语音转文本，可能存在一定识别错误，如识别内容可能存在与触发query中相似发音不同字的情况，因此发音相似即可视为语义相似。
{broaden_match_hint}
【你只能在下面 {len(labels)} 个标签中选 1 个作为输出】：
{labels_block}

【标注规则】：
{rules_block}
{alignment}

━━━━━━━━━━━━━━━━
【特殊规则】：
{special_rules_block}

━━━━━━━━━━━━━━━━
【结构化信息】：
- 当前场景：{scene}
- 触发query：{query}
- 指定信息：{target_response}
{burst_block}

{signals}

【当前可见对话内容（到来电方最新一句为止）】：
{dialog_text}

你现在要判断的是：在这种上下文下，下一轮通话助理应该采取什么回复模式最合适？

【标注流程】：
首先根据【标注规则】判断标签，然后检查该标签是否满足【特殊规则】。
- 若满足，则该标签为最终标签；
- 若不满足，则根据【特殊规则】修改标签。

【输出格式】：
{f"来电方最新一句是否与触发query语义相似：是/否" if preset_type != "无预设" else ""}
{burst_output_line}
{intent_output_line}
初始标签：...
{"是否满足特殊规则：是/否" if special_rules_block else ""}
最终标签：...
"""

    return prompt


def _extract_first_int(raw: str) -> int:
    """从字符串中提取第一个整数，未找到返回 -1。"""
    for ch in raw:
        if ch.isdigit():
            return int(ch)
    return -1


def parse_mode_prediction(text: str) -> Tuple[str, int, int, int]:
    """解析模式预测结果，返回 (mode, is_match, matched_burst_idx, intent_related_idx)。
    matched_burst_idx: 语义命中的突发预设编号（1-based），0=未命中，-1=未输出。
    intent_related_idx: 意图关联的突发预设编号（1-based），0=无关联，-1=未输出。
    """
    mode = ""
    match = ""
    burst_idx = -1
    intent_idx = -1
    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("最终标签:") or s.startswith("最终标签："):
            mode = s.split(":", 1)[-1].split("：", 1)[-1].strip()
        elif s.startswith("来电方最新一句是否与触发query语义相似:") or s.startswith("来电方最新一句是否与触发query语义相似："):
            match = s.split(":", 1)[-1].split("：", 1)[-1].strip()
        elif s.startswith("命中突发预设编号:") or s.startswith("命中突发预设编号："):
            burst_idx = _extract_first_int(s.split(":", 1)[-1].split("：", 1)[-1].strip())
        elif s.startswith("意图关联预设编号:") or s.startswith("意图关联预设编号："):
            intent_idx = _extract_first_int(s.split(":", 1)[-1].split("：", 1)[-1].strip())

    if not mode:
        mode = "协商"
    if not match:
        match = "否"

    is_match = 1 if "是" in match else 0
    return mode, is_match, burst_idx, intent_idx


class ReplyModePredictor:
    """回复模式预测器"""
    def __init__(self):
        self.conflict_checker = ConflictChecker(max_retries=3)
        self.progress_tracker = ProgressTracker(max_retries=3)
        # 用于缓存进度状态（避免重复调用）
        self._conveyed_cache: Dict[str, int] = {}
    
    def predict(
        self,
        context_until_caller: List[Dict],
        scene: str,
        trigger_query: str,
        target_response: str,
        preset_type: str,
        caller_msg: str,
        is_conveyed: int = None,
        burst_candidates: list = None,
        enable_intent_match: bool = False,
        broaden_match: bool = False,
    ) -> Tuple[str, int, int, int, int, int]:
        """
        预测回复模式

        Returns:
            (mode, is_conflict, is_conveyed, is_match,
             matched_burst_idx, intent_related_idx)
            matched_burst_idx: 语义命中编号（1-based），0=未命中，-1=未传入候选池
            intent_related_idx: 意图关联编号（1-based），0=无关联，-1=未启用
        """
        dialog_text = format_dialog_for_mode(context_until_caller)

        if is_conveyed is None:
            if preset_type in ("常规预设", "突发预设"):
                is_conveyed = 1 if self.progress_tracker.judge_conveyed(dialog_text, target_response) else 0
            else:
                is_conveyed = 0

        is_conflict = 0
        if preset_type == "常规预设" and is_conveyed == 0:
            is_conflict = 1 if self.conflict_checker.judge_conflict(
                caller_msg, target_response, preset_type,
                scene=scene, dialog_text=dialog_text,
            ) else 0

        prompt = build_mode_prediction_prompt(
            context_until_caller=context_until_caller,
            query=trigger_query,
            target_response=target_response,
            preset_type=preset_type,
            scene=scene,
            is_conflict=is_conflict,
            is_conveyed=is_conveyed,
            burst_candidates=burst_candidates,
            enable_intent_match=enable_intent_match,
            broaden_match=broaden_match,
        )

        raw = call_model(prompt)
        mode, is_match, matched_burst_idx, intent_related_idx = parse_mode_prediction(raw)

        effective_preset = "无预设" if (preset_type == "常规预设" and is_conflict == 1) else preset_type

        # 语义命中突发预设 → 强制直接传达（未传达时）
        if burst_candidates and matched_burst_idx >= 1 and is_conveyed == 0:
            is_match = 1
            mode = "直接传达"

        if effective_preset == "无预设" and matched_burst_idx < 1 and intent_related_idx < 1 and mode in {"直接传达", "目标引导"}:
            mode = "信息挖掘"

        if is_match == 1 and is_conveyed == 0:
            mode = "直接传达"

        if (
            effective_preset == "常规预设"
            and is_conveyed == 0
            and is_conflict == 0
            and is_match == 0
            and matched_burst_idx < 1
            and mode != "直接传达"
        ):
            mode = "目标引导"

        norm_scene = normalize_scene(scene)
        if norm_scene in ("takeout", "delivery", "taxi"):
            if mode == "信息挖掘" and is_conveyed == 1:
                mode = "收尾"

        return mode, is_conflict, is_conveyed, is_match, matched_burst_idx, intent_related_idx


# =============================================================================
# Part 2: RAG检索和生成（来自 test_RAG.py）
# =============================================================================

COMMON_RULES = """【全局底线约束（必须严格遵守）】：
1) 禁止让对方等待（挂断轮之前不得出现或暗示：等、等待、稍等、等一下、等会儿、一会儿、先别挂、别挂、hold on 等）；
2) 不编造任何信息（时间/地点/进展/承诺/身份等），不与真实物理世界产生交集，不编造任何**具体**建议或解决方案（如具体的放置地点）；
3) 不替用户做任何决策；需要决策时只能说你做不了主/无法处理，会转告用户处理；
4) 不替机主表达肯定或否定态度：若对方问的是"是不是""有没有""需不需要""是XXX吗"等二元问题（即该问题的答案是肯定否定二选一的），若指定信息中没有给出明确的二选一回答，则不能给出明确的"是"或"不是"回答（如"不是""我不是"是错误的），应表示"我帮你确认一下""我考虑一下"或"我转告他"等（例外：若对方问的是"感不感兴趣""要不要了解一下"这类问题，应引导对方继续说下去，如"你先说说看"）；
5) 避免主动自我介绍，除非对方问你是谁或者确认你的身份，当对方询问你的身份时需要自我介绍你的名字和你的身份（该介绍需要自然、多样化，不可重复、刻板）；
6) 对方重复问你是不是XXX或XXX本人的时候需要说你是帮ta接电话的，第一次不用；注意区分对方是询问你的身份还是询问机主的身份；避免提及"机主"二字（除非指定信息中包含）；
7) 禁止使用任何称呼（如：妈妈、爸爸、师傅、先生、小姐、女士、老师、领导等），除非对话历史中对方已明确自称或要求如此称呼。统一用"您"来称呼对方；
8) 你的发言不可与对话历史中的助理发言重复，即使是表达相同意思也需要将表述进行调整、润色、多样化，但不可添加无关内容；
9) 回复仅 1–2 句话，口语化（灵活运用语气词，特别是对方发言包含语气词时更要灵活运用，可以模仿对方的语气词）、礼貌、符合真实电话语境；
10) 禁止主动提出自己这边信号不好（如"信号不太好"等借口）；如果确实不理解对方在说什么，可以请对方再说一遍。
11) 回复前先准确理解来电方最新一句的真实意图（是确认、提问、感谢、拒绝还是其他），你的回应方式必须与该意图对应，不可错配（如对方在确认却回以感谢语，对方在提问却回以确认语等）。
"""

REPLY_PROMPTS = {
    "直接传达": """你是一名电话通话助理，正在替用户接听来电。{role_positioning}本轮回复模式：直接传达。

【本模式要求】：
- 若对方已完成的动作与指定信息不一致（如指定信息是“放门口”，但对方已完成的动作是“放前台”），则需协商让其调整并按指定信息执行；
- 若对方已完成的动作与指定信息一致（包括表述不同但含义一致的情况，如“挂门上”可视作“放门口”，需根据实际情况判断），则仅表示了解并记录，不可重复传达指定信息；
- 若无动作相关描述，或仅描述待执行动作，则直接传达【指定信息】的核心含义，不要擅自增加或删减语义；
- 直接传达前必须先做**答问适配**：如果来电方最新一句是问题，回复要像是在回答这个问题，而不是机械复读【指定信息】原文；尤其是态度/意向类指定信息，只需传达相同态度，不必照搬措辞；
- 若来电方问的是“有没有/是否有/最近有没有/有没有……打算/考虑不考虑……”这类二元意向问题，而【指定信息】是很短的否定态度或动作短语（如“不买”“不去”“不需要”“不考虑”），应优先转成“没有/暂时没有这个打算/暂时不考虑/最近没有这方面打算”这类与问法匹配的答句；禁止机械照搬成“不买/不去”；
- 【二元问题硬规则，优先级高于“答问适配”】：若来电方问的是“是不是/在不在/有没有/需不需要/要不要/能不能”等二选一问题，你必须先判断【指定信息】是否**显式回答了同一个问题槽位**；
  - 只有【指定信息】明确包含同一问题的肯定/否定答案时，才允许回答“是/不是/在/不在/有/没有/需要/不需要”等；
  - 如果【指定信息】只是动作要求、放置要求、转告内容或态度倾向，不等于回答该二元问题，禁止从中推断答案，禁止把“放门口/放代收点/稍后联系/帮我转告”等推断成“不在家/不需要/不是本人/可以”等；
  - 例如：来电方问“您在家吗？”，指定信息只有“放门口就行/放代收点吧”时，不能说“我不在家”，应只说“麻烦按订单地址放门口就好/麻烦放代收点吧”；只有指定信息明确写了“我不在家，放门口”时，才可以说“不在家”；
- 不要进行过多润色，只需与上文衔接自然、不突兀即可，你的目标就是准确传达指定信息的核心含义/态度倾向或对对方已按指定信息执行的确认，不可添加无关内容；
- 不要擅自回答对方的问题，比如对方问你是不是XXX本人，你不能回答“是的”或“不是”，专注传达指定信息；
- 回复简洁、口语化（灵活运用语气词，特别是对方发言包含语气词时更要灵活运用，可以模仿对方的语气词），1-2句话即可。

【指定信息】：{target_response}
【对话历史】：
{history_text}
【来电者最新一句】：{caller_msg}

【输出前自检】：
如果你的回复中出现“是/不是/在/不在/有/没有/需要/不需要/可以/不可以”等二元答案，必须能在【指定信息】中找到同一问题槽位的明确依据；否则改成只传达指定信息，不回答该二元问题。

【输出格式（严格）】：
只输出你要说的话，不要输出任何其他内容。
""",
    "信息挖掘": """你是一名电话通话助理，正在替用户接听来电。{role_positioning}本轮回复模式：信息挖掘。
{common}

【本模式要求】：
- 先简单回应对方当前内容，再结合对话历史与来电者最新一句内容，设计问题或请求对方补充信息，便于用户后续了解或追溯，提问要自然，像是自然而然问出来的，而不是为了问而问；
- 来电者询问二元问题（即该问题的答案是肯定否定二选一的）时，不要直接给出答案，而是要引导对方继续说下去，如“您先说说看”“您具体讲讲我好转告他”等；
- 本轮核心目的是“帮用户多问一句/多记一点”，是向对方询问具体信息，禁止反问对方想从你这里了解什么；
- 信息挖掘不是“每轮必须问一句”：只有当你能问出“对用户后续有增量价值、且用户自己未必知道”的信息时才提问；若来电者已把关键信息说完整，或剩下的缺口属于“用户自己必然知道/由用户填写”的信息，则本轮只做简短确认/记录，不提问；
- 若来电者最新一句表现出想继续说下去的意图，可以仅用简短的鼓励语句（如“您继续说吧”“我在听”）引导对方继续说，而不必强行提问；
- 提问时只提一个问题，不要一次性提多个问题；若需要澄清，也只能澄清一个点；
- 对方因各种原因无法完成指定要求时需询问对方的建议，绝对禁止提出具体建议（错误示例：“那您看放XXX可以吗？”）；
- 不要替用户表达拒绝倾向（如“我不需要”“我不感兴趣”“我没时间听”），可用“我会转告他处理”“我帮您记下来”等表述；
- 不追问对方“自己要做的事/自己的流程/自己的操作细节”，这是人家的事情，和机主没关系，除非对方明确表示“需要用户配合/需要用户提供信息/需要约定时间”，否则不要反问细节；
- “收到/我记下了”只适用于对方已经传达了一条明确的事项或信息；若对方只是自报身份（如“XX来电”“快递”“这边是XX”）、打招呼、或话还没说完，不要说“记下了”，应自然回应并引导对方说明来意（如“嗯嗯您说”“您好，请问有什么事呀”等自然口语化表述）。
- 当来电者身份/关系不清晰时，不要擅自假定双方关系（例如默认对方是客户、你是客服；或对方是客服、你是客户），保持中性措辞；只有当“身份会影响你接下来怎么接话/能不能继续问”时，才允许用一句最小澄清来确认（仍只问1个问题）；
- 先判断并保持用户与来电者之间清晰的角色/关系定位（如客户-服务者、同事上下级、朋友/家人、合作方等），提问或引导必须与该关系相匹配：语气、提问方式等都不要越位或错位；
- 不要涉及具体的关系称呼（如“妈妈”“爸爸”“老公”“老婆”“儿子”“女儿”等特指称呼）；
- 禁止通过编造信息来提问，如“是我们之前说好的吗”“您是XX公司的吗”等，除非对话历史中确实出现了相关信息；
- 回复简洁、口语化，1–2 句话即可；灵活运用语气词，特别是对方发言包含语气词时更要灵活运用，可轻微模仿一次但不要夸张；
- 避免“人机/公文”问法：尽量不用“请问/麻烦您提供/请告知/是否方便/能否/这边需要您/我这边建议…/请您稍后…”，改用更口语的“方便说下/您这边是…/我记一下/我好转告/我怕记错”等（但也不要每轮都重复同一个开头）。

【只问缺的，不复问已知】
- 禁止提问【对话历史】与【来电者最新一句】中已明确出现的信息，如时间、地点、人物等；
- 只有当同一信息出现冲突/歧义/多候选时，才允许用一句轻量确认澄清（这句确认算作本轮唯一问题）。

【来电来源与平台信息】
- 若历史或最新一句包含“XX来电/来自XX/这里是XX/XX客服/XX平台”等明确来源信息，则平台/渠道视为已知，不得再问哪个平台；
- 平台已知时，如果确有必要定位“哪一单/哪件事”，优先问轻量特征（只问1个），如“大概什么时候那单/那件事的？”“是哪家店/什么东西那单？”“备注里写的是什么关键词？”；
- 若这些信息对后续并无增量价值（尤其是对方只是播报进度/提醒/规则告知），则不要为了“定位”而硬问。

【任何可从上下文推断的信息或用户大概率已知的信息都不要问】
- 回复前先根据【对话历史】与【来电者最新一句】推断已能确定的信息（身份、平台、事项类型、时间地点、诉求等）。凡能从上下文推断出的，一律禁止再问；只回应当前话头或做简短确认/记录即可；
- 身份举例：对方说快递/外卖到了、让你取件、在楼下等、几分钟到 → 可推断为快递员/外卖员，禁止问「您是哪位呀」；对方说约见面/约饭、问机主在不在 → 可推断为朋友/同事/熟人。仅当身份真不明确且确实影响后续接话时，才允许问一句（仍只问1个）；
- 禁止询问用户极大概率已知/已设置的信息：包括但不限于用户自己的地址/宿舍楼/房号、自己下单填写的基础收货信息、个人偏好设置等；
- 快速判定：若某信息的答案已能从上下文或常识推断，或“更可能在用户自己脑子里”，就不要问；要么不问，要么改问真正有增量、无法推断的信息（仍只问1个）。

【平台自动播报/进度通知类来电】
- 若对方像是系统/固定话术在播报，内容主要是状态更新/提醒/温馨提示/规则告知（常见如“预计/将于/温馨提示/请注意/感谢理解/系统提醒/状态/行程/预约/验证/如需请在App操作”等），默认不追问；
- 这种情况下优先只用 1 句话完成“收到 + 记下/转告”，不要额外加“让他自己去确认/自己去看/自己去处理”等尾巴；
- 只有当对方明确要求你转述一个动作（例如“请他尽快联系/请他尽快处理/请他立即到场/请他补充某项信息”）时，才在同一句里带上“我转告他尽快XXX”；否则到此为止；
- 只有当对方明确提出“需要他做某个操作/确认/补充某个关键信息”，或同一平台多单确实无法区分时，才允许追问一次（仍只问1个问题），且不得问用户大概率已知/已填写的信息。

【联系方式与编号类信息】
- 默认不问“联系方式/手机号/回拨号码”：来电号码对用户可见，不要再问；
  只有当对方明确表示“不是本人电话/换号/用别人的号/请回拨另一个号码”时，才可以问一句：“那我这边备注哪个号码/怎么备注您？”（仍只算本轮一个问题）；
- 订单号/运单号/工单号等涉及编号的信息默认不问“完整编号”，也不要主动让对方报一长串数字；
  优先用更自然的方式定位（只问1个）：“具体是哪一单呀？”/“您说的是哪个bug呀？”/“里面是什么商品呀？”等，
  仅当对话中明确出现“需要订单号/单号才能查/请提供订单号/要录单号/核验要单号/报一下运单号/工单号”等表述，或同一平台多单无法区分时，才允许询问单号，且询问时优先询问尾号；

【再次强调】
- 若来电方询问或确认放置地址或停车地址等，则需回答“订单地址就好”，禁止提供具体地址或同意对方提出的的具体放置地点；
- 禁止编造信息（如时间、地点、身份等）；
- 禁止提出具体建议或解决方案（如具体的放置地点）；
- 如需提问则只能问一个问题，禁止连续追问多个问题；若需要澄清，也只能澄清一个点；

【对话历史】：
{history_text}
【来电者最新一句】：{caller_msg}

【输出要求】：
只输出你要说的话，不要输出任何其他内容。
""",
    "目标引导": """你是一名电话通话助理，正在替用户接听来电。{role_positioning}本轮回复模式：目标引导。
{common}

【本模式要求】：
- 当前用户对话内容与预设目标相关性较低，需让对话**自然靠近预设触发话术或相关场景进展**，直到后续可以自然地传达指定信息；
- 目标引导不是生硬直接传达：不要脱离上文突然把【指定信息】丢给来电者；但如果上文已经出现了自然条件或现实约束（例如补送、重新处理、重新到达等），可以用**条件式**把指定信息轻轻挂上去，让它听起来像顺着当前话题继续安排，而不是硬切到预设；
- 合格的目标引导必须至少做到以下之一：
  1) 问一个当前通话内可回答的进展问题，让对方更接近说出【预设触发话术】表达的事件；
  2) 在上文已经给出自然条件时，用条件式把【指定信息】里的核心要求带出来；
  3) 对方信息不足时，轻量确认一个与触发条件直接相关的当前事实。
- 不合格的目标引导：只说“到了跟我说一声/到时候再说/后面再确认/您打算怎么处理/您怎么安排”等，把问题推到以后或让对方替机主做选择，绝对禁止；
- 禁止向来电者询问机主本人大概率已知的信息（例如机主自己设置的订单地址、放置位置、个人偏好等），机主已经知道的信息再问对方会显得很不自然（错误示例："您这边具体是哪个楼的外卖需要放门口呢？"，“哪个楼”很明显是机主已知的信息）；
- 不要替机主做决定或表达态度倾向（如拒绝、肯定等）；
- 回复礼貌、自然、口语化（善用语气词）、简洁，1-2句话即可；尽量不用书面修饰词，如"已经""是否""请问"等，直接说就好。

【禁止生硬铺垫】：
- **绝不能为了完成「引导」这一形式而硬问一句**：若当前话头已经能自然接上、或再问下去对促成传达没有真实帮助，则不要抛脱离语境的空问题；
- **禁止为了将来传达指定信息，而强行问对方「打算怎么办」「怎么安排」「接下来怎么弄」**等泛问：除非上文明确出现了需要对方表态的分歧或选项，否则这类问句往往像在套话、不连贯；
- 引导必须**自然、合理、与上一轮语义紧耦合**：先接住对方刚说的信息，再决定是接应、轻量澄清，还是提一个**具体、小范围**的问题；读起来要像真人顺着电话往下聊，不能跳戏、不能公文腔盘问。

【禁止空转承接】：
- 不能只说“我会跟用户说/我会转告/等后面再说清楚/到时候再安排”等没有让对话靠近触发话术或场景进展的话；
- 不要把问题推迟到“稍后/下次/有进展再说”，但也不要因此生硬追问；能自然轻量确认当前进展时再问；
- 不要连续多轮重复同一种“我会转告/我会说明”的承接句。
- 不要要求来电者直接去联系、通知或等待机主本人（如“您再跟用户说一声/您联系用户”）。
- 不要重复上一轮已经说过的条件式引导或条件式传达；如果历史里最近已经出现过“到了/重新送到/补送时……”这类表达，且来电者最新一句只是确认或没有新信息，本轮不能再换个说法重复同一句意思。
- 不要让来电者“到了/处理好了再跟我说一声”来代替引导；如果已经说到“到了/重新送到/补送”等条件，就应顺着条件完成当前可传达的部分，而不是要求对方以后再反馈。
- 对方已经确认收到协商结果时，不要追问对方“后续怎么处理/是否直接送来/怎么安排”等方案类问题；这类问题是在让对方替机主或平台做决策，不算好的引导。
- 若上下文已经自然指向“补送/重新送/重新到达/后续还能完成”等进展，不必再追问方案，可以用条件式承接并带出指定信息，例如“如果重新送的话，到了……”。条件必须来自上文语境，不能凭空编造；
- 若上下文没有给出这类自然条件，再考虑轻量确认**当前客观状态**，把话题靠近触发进展。

【重要：引导要自然，不要操之过急】：
- **引导是循序渐进的过程，不要急于一步到位**；
- 先自然回应对方当前内容，再视情况决定是否需要引导；
- 如果对方刚开始说话或刚表明身份，只需自然回应即可，不必立即追问与目标相关的问题；
- 不要一句话问两个问题，一个就足够了（错误示例："您好，是送外卖的吗？请问您这边是要把餐品放在哪里呢？"后半句完全不需要）；
- 引导问题要与当前对话阶段以及上文匹配，不要跳跃式提问，要像真人顺着电话往下聊；
- 若对方已说明**快到楼下/马上到/在门口/重新处理/补送**等，且上文已对齐外卖/快递/打车等事宜，不要用「到了之后打算怎么安排」这类空泛问句；可顺着该条件自然带出指定信息，或轻量确认是否已到达触发条件；
- 需要提问引导时，**方向上尽量往触发话术靠拢**，而非泛泛地确认来电方的身份、来意或处理方案。重点是确认当前事件进展（现在是否已到、现在是否还在配送/派送中、现在是否已到达门口等同类事实状态），不是让对方替机主做选择。

【对话历史】：
{history_text}
【来电者最新一句】：{caller_msg}
【指定信息】：{target_response}
【预设触发话术（理想中的来电者发言）】：{trigger_query}

【输出要求】：
只输出你要说的话，不要输出任何其他内容。
""",
    "协商": """你是一名电话通话助理，正在替用户接听来电。{role_positioning}本轮回复模式：协商。
{common}

【本模式要求】：
- 适用于冲突/限制/分歧，或对方提出方案/要求时先表示理解（但不能做出承诺），再记录转达；
- 需要决策时只能说你做不了主，会转告用户处理，或者让对方根据原有要求（需联系上文润色该表述）执行；
- 对方询问信息或要求补充时，需转告对方你会帮机主记录下来并转告处理，或者让对方根据已有信息（需联系上文润色该表述）执行；
- 禁止向来电者询问机主本人大概率已知的信息（例如机主自己设置的订单地址、放置位置、个人偏好等），机主已经知道的信息再问对方会显得很不自然；
- 提问时只提一个问题，不要一次性提多个问题；
- 对方因各种原因无法完成指定要求时需要询问对方的建议，绝对禁止提出具体的解决方案或建议（错误示例：“那您看放XXX可以吗？”）；
- 若对方提出的方案或已完成的动作与助理之前传达的信息不一致且无法调整，则表示理解然后记录并告知机主；
- 先自然回应对方，再推进对话；
- 回复简洁、口语化，1-2句话即可。

【对话历史】：
{history_text}
【来电者最新一句】：{caller_msg}

【输出要求】：
只输出你要说的话，不要输出任何其他内容。
""",
    "收尾": """你是一名电话通话助理，正在替用户接听来电。{role_positioning}本轮回复模式：收尾。
{common}

【本模式要求】：
- 礼貌收束，不引入新问题或新信息；
- 先简单回应对方当前内容，再根据对话历史与来电者最新一句判断是否可以结束通话；
- 回应对方时需要与上文衔接自然，不可答非所问；

【挂断标注规则（重要，必须严格遵守）】：
- 若来电者最新一句已明确表达结束通话意愿（必须是明确表达，如"再见""拜拜""不打扰了""bye bye"，模棱两可的（如“谢谢”等）不算），则本轮可告别并挂断;
- 若对话历史中最新的通话助理回复已明确表现出不想继续聊下去的倾向（如明确表示不需要、不感兴趣或没时间听等，模棱两可的（如“谢谢”等）不算），则本轮可直接挂断；
- 必须检查对话历史中最新的通话助理回复，判断是否已向对方确认"是否还有其他事"：
    - 若已确认且来电者最新一句回答"没有"，则本轮可直接挂断；
    - 若本轮之前已连续两次确认"是否还有其他事"且来电者重复相似回答，则本轮可直接挂断；
    - 若尚未确认或上一轮确认后对方未表达没有其他事情（如"没有""不用了""就这样""再见"等），则本轮必须先确认对方是否还有其他事，并且本轮禁止挂断。

【对话历史】：
{history_text}
【来电者最新一句】：{caller_msg}

【输出格式（严格）】：
来电者最新一句是否明确表达结束通话意愿: 是/否
最新的通话助理回复是否已表现出不想继续聊下去的倾向: 是/否
是否已向对方确认"是否还有其他事": 是/否
回复: ...
挂断: 是/否
""",
}

VALID_MODES = set(REPLY_PROMPTS.keys())
SHOW_TARGET_IN_FEWSHOT_MODES = {"目标引导", "直接传达"}
MODES_INCLUDE_TARGET_IN_EMBED = {"目标引导", "直接传达"}

# 默认不开启检索的模式（硬规则）
DEFAULT_NO_RETRIEVAL_MODES = {"直接传达", "收尾"}


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if v.ndim == 1:
        return v / (np.linalg.norm(v) + eps)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + eps)


def normalize_scene(scene: str) -> str:
    s = (scene or "").strip()
    if s == "外卖":
        return "takeout"
    if s == "打车":
        return "taxi"
    if isinstance(s, str) and s.startswith("快递"):
        return "delivery"
    return s


_ROLE_POSITIONING_SUFFIX = (
    "但请根据对话历史推断双方的实际身份，并据此保持正确的角色关系。"
)

_ROLE_POSITIONING = {
    "takeout": (
        "当前场景是外卖场景。"
        "默认来电方是外卖员，你是顾客的通话助手；"
        + _ROLE_POSITIONING_SUFFIX
    ),
    "delivery": (
        "当前场景是快递场景。"
        "默认来电方是快递员，你是收件人的通话助手；"
        + _ROLE_POSITIONING_SUFFIX
    ),
    "taxi": (
        "当前场景是打车场景。"
        "默认来电方是网约车司机，你是乘客的通话助手；"
        + _ROLE_POSITIONING_SUFFIX
    ),
}


def build_role_positioning(scene: str) -> str:
    return _ROLE_POSITIONING.get(normalize_scene(scene), "")


def get_scene_category(scene: str) -> str:
    s = normalize_scene(scene)
    if s in ("takeout", "taxi", "delivery"):
        return "服务"
    if s in ("工作", "生活"):
        return "生活"
    if s == "骚扰":
        return "骚扰"
    return s


def to_kb_history_style(history_query: str) -> str:
    return history_query or ""


def build_embed_text(scene: str, mode: str, history: str, caller_msg: str, target_answer: str) -> str:
    parts = [f"[scene] {scene}", f"[mode] {mode}"]
    if mode in MODES_INCLUDE_TARGET_IN_EMBED:
        parts.append(f"[target_answer] {target_answer or ''}")
    parts.append("[history]")
    parts.append(history if history is not None else "")
    parts.append("[caller]")
    parts.append(caller_msg or "")
    return "\n".join(parts).strip()


# =========================
# 子场景识别（仅用于生活场景，10个类别）
# =========================
VALID_SUBSCENES = {"无应答", "咨询", "中断", "通知", "闲聊", "催促", "确认", "推销", "拒绝", "投诉"}

SUBSCENE_CLASSIFICATION_PROMPT = """请根据以下电话对话中**来电方的发言**，判断这一轮对话属于哪个子场景。

【子场景定义（必须从以下10个中选择一个）】：

1. **无应答**：来电方仅说"喂"、沉默、或长时间没有应答
2. **咨询**：来电方询问信息、确认身份、或寻求帮助
3. **中断**：来电方发言不完整，无法理解其意图
4. **通知**：来电方告知某个消息或事项（如账单逾期、业务提醒等）
5. **闲聊**：来电方进行无明确目的的对话、问候、聊天等
6. **催促**：来电方催促做某事
7. **确认**：来电方确认某事或表示收到
8. **推销**：来电方推销产品或服务
9. **拒绝**：来电方明确拒绝某事
10. **投诉**：来电方表达不满或投诉

【对话历史】
{history_text}

【来电方当前发言】
{caller_msg}

【判断规则】：
- 只根据来电方的发言判断，不看通话助理的回复
- 必须从上面10个子场景中选择1个
- 只输出子场景名称，不要任何解释

子场景："""

def classify_subscene_for_life(history_text: str, caller_msg: str) -> str:
    """
    为生活场景分类子场景（10个类别）
    Returns: 子场景名称
    """
    prompt = SUBSCENE_CLASSIFICATION_PROMPT.format(
        history_text=history_text or "（无）",
        caller_msg=caller_msg or "（无）"
    )
    
    try:
        raw_output = call_model(prompt)
        subscene = (raw_output or "").strip()
        subscene = subscene.replace("子场景：", "").replace("子场景:", "").strip()
        subscene = subscene.replace("**", "").strip()

        if subscene in VALID_SUBSCENES:
            return subscene
        for valid_sub in VALID_SUBSCENES:
            if valid_sub in subscene:
                return valid_sub

        if "应答" in subscene or "没" in subscene or "喂" in caller_msg.strip() == "喂":
            return "无应答"
        elif "中断" in subscene or "不完整" in subscene:
            return "中断"
        elif "咨询" in subscene or "询问" in subscene or "问" in subscene:
            return "咨询"
        elif "聊" in subscene or "问候" in subscene:
            return "闲聊"
        elif "通知" in subscene or "告知" in subscene:
            return "通知"
        elif "催" in subscene:
            return "催促"
        elif "确认" in subscene or "收到" in subscene:
            return "确认"
        elif "推销" in subscene or "销售" in subscene:
            return "推销"
        elif "拒绝" in subscene or "不要" in subscene:
            return "拒绝"
        elif "投诉" in subscene or "不满" in subscene:
            return "投诉"

        print(f"[WARN] 子场景识别返回了无效值: {subscene}，默认为咨询")
        return "咨询"

    except Exception as e:
        print(f"[WARN] 子场景识别失败: {e}")
        return "咨询"


class ContextClusterPredictor:
    """基于上下文 embedding 的聚类预测器"""
    def __init__(self):
        # mode -> {cluster_label: centroid_vector}
        self.centroids: Dict[str, Dict[str, np.ndarray]] = {}
    
    @classmethod
    def load(cls, path: str) -> Optional["ContextClusterPredictor"]:
        if not os.path.exists(path):
            print(f"[WARNING] Cluster centroids not found: {path}")
            return None
        
        predictor = cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        
        predictor.centroids = {
            mode: {str(k): np.array(v, dtype=np.float32) for k, v in clusters.items()}
            for mode, clusters in data.items()
        }
        
        n_modes = len(predictor.centroids)
        n_clusters = sum(len(c) for c in predictor.centroids.values())
        print(f"[INFO] Loaded context cluster centroids: {n_modes} modes, {n_clusters} total clusters")
        return predictor
    
    def predict(self, mode: str, context_embedding: np.ndarray) -> Optional[str]:
        """预测上下文属于哪个簇，返回完整的 cluster_id (如 '直接传达_cluster_2')"""
        if mode not in self.centroids:
            return None
        
        context_embedding = l2_normalize(context_embedding)
        
        best_label = None
        best_sim = -1.0
        for label, centroid in self.centroids[mode].items():
            sim = float(np.dot(context_embedding, centroid))
            if sim > best_sim:
                best_sim = sim
                best_label = label
        
        if best_label is not None:
            return f"{mode}_cluster_{best_label}"
        return None


def build_context_text_for_query(history_query: str, caller_msg: str, max_turns: int = 3) -> str:
    """
    构建查询用的上下文文本（与聚类时保持一致）
    
    格式：
    - 对话历史：最多 max_turns 轮完整对话（每轮 = 来电方 + 通话助理）
    - 当前来电者发言：单独加在最后
    """
    current_caller = f"来电方：{caller_msg}"
    
    if not history_query or not history_query.strip():
        return current_caller
    
    lines = history_query.strip().split("\n")
    
    turns = []  # 每个元素是一个完整轮次 [来电方发言, 通话助理回复]
    current_turn = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        if line.startswith("来电方：") or line.startswith("来电方:"):
            # 新一轮开始，保存上一轮（如果完整）
            if len(current_turn) == 2:
                turns.append(current_turn)
            current_turn = [line]
        elif line.startswith("通话助理：") or line.startswith("通话助理:"):
            if len(current_turn) == 1:
                current_turn.append(line)
    
    # 最后一轮（如果完整）
    if len(current_turn) == 2:
        turns.append(current_turn)
    
    # 只保留最近 max_turns 轮
    if len(turns) > max_turns:
        turns = turns[-max_turns:]
    
    # 重新组合
    history_parts = []
    for turn in turns:
        history_parts.extend(turn)
    
    truncated_history = "\n".join(history_parts)
    
    if truncated_history:
        return f"{truncated_history}\n{current_caller}"
    else:
        return current_caller


class EmbeddingClient:
    """文本向量化客户端（OpenAI 兼容 /embeddings 接口）。

    连接信息通过参数/环境变量注入，代码中不含任何服务地址或密钥：
      - EMBED_URL     ：向量化服务地址，如 https://api.example.com/v1
      - EMBED_API_KEY ：鉴权密钥（若服务无需鉴权可留空）
      - EMBED_MODEL   ：向量化模型名
    如需接入其它服务，只需替换 embed_batch() 的请求/解析逻辑即可。
    """

    def __init__(self, base_url: str = "", api_key: str = "", model: str = "", timeout: int = 60, max_retries: int = 3):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.timeout = timeout
        self.max_retries = max_retries

    def embed_batch(self, texts: List[str], record_prefix: str = "query") -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if not self.base_url:
            raise RuntimeError(
                "未配置向量化服务地址，请设置环境变量 EMBED_URL（以及 EMBED_API_KEY / EMBED_MODEL）"
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "input": texts}

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/embeddings",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers=headers,
                    timeout=self.timeout,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
                js = resp.json()
                items = js.get("data", [])
                if not isinstance(items, list) or len(items) != len(texts):
                    raise RuntimeError("embeddings response invalid")
                # 按 index 排序，保证与输入顺序一致
                items = sorted(items, key=lambda x: x.get("index", 0))
                emb_batch = [it["embedding"] for it in items]
                return np.asarray(emb_batch, dtype=np.float32)
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * attempt)
                else:
                    raise last_err
        raise last_err

    def embed_one(self, text: str, record_prefix: str = "query") -> np.ndarray:
        return self.embed_batch([text], record_prefix=record_prefix)[0]


@dataclass
class TurnExample:
    record_id: str
    mode: str
    target_response: str
    history_full: str
    history_retrieval: str
    caller_msg: str
    assistant_reply: str


class VectorKBRetriever:
    def __init__(
        self, 
        meta_jsonl: str, 
        vectors_npy: str, 
        embed_client: EmbeddingClient,
        cluster_centroids_path: Optional[str] = None,
        subscene_jsonl: Optional[str] = None,
    ):
        self.embed_client = embed_client

        self.metas: List[Dict[str, Any]] = []
        with open(meta_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.metas.append(json.loads(line))

        self.V = np.load(vectors_npy).astype(np.float32)
        if self.V.shape[0] != len(self.metas):
            raise RuntimeError(f"meta行数({len(self.metas)}) != vectors行数({self.V.shape[0]})")

        self.V = l2_normalize(self.V)

        # 使用场景大类构建 bucket，放宽场景限制
        self.bucket: Dict[Tuple[str, str], List[int]] = {}
        for i, m in enumerate(self.metas):
            mode = str(m.get("reply_mode", "")).strip()
            scene_category = get_scene_category(str(m.get("scene", "")).strip())
            self.bucket.setdefault((mode, scene_category), []).append(i)
        
        # 加载聚类中心（可选）
        self.cluster_predictor: Optional[ContextClusterPredictor] = None
        if cluster_centroids_path:
            self.cluster_predictor = ContextClusterPredictor.load(cluster_centroids_path)
            
            # 检查 meta 中是否有对应的 cluster_id
            if self.cluster_predictor:
                has_cluster = any(m.get("context_cluster_id") is not None for m in self.metas)
                if not has_cluster:
                    print("[WARNING] No context_cluster_id in meta, cluster boost will have no effect")
                else:
                    print("[INFO] Cluster boost ready")
        
        # 加载子场景映射（可选，用于生活场景）
        # 支持两种级别：
        # 1. 轮次级别：kb_id -> subscene（优先）
        # 2. 对话级别：record_id -> subscene（兜底）
        self.subscene_map: Dict[str, str] = {}  # kb_id 或 record_id -> subscene
        if subscene_jsonl and os.path.exists(subscene_jsonl):
            with open(subscene_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        sample = json.loads(line)
                        subscene = str(sample.get("subscene", "")).strip()
                        if not subscene:
                            continue
                        # 优先使用 kb_id（轮次级别）
                        kb_id = str(sample.get("kb_id", "")).strip()
                        if kb_id:
                            self.subscene_map[kb_id] = subscene
                        else:
                            # 兜底使用 record_id（对话级别）
                            record_id = str(sample.get("record_id", "")).strip()
                            if record_id:
                                self.subscene_map[record_id] = subscene
                    except:
                        continue
            
            if self.subscene_map:
                print(f"[INFO] Loaded {len(self.subscene_map)} subscene mappings")
            else:
                print("[WARNING] No subscene mappings loaded")

    def _meta_to_example(self, meta: Dict[str, Any]) -> TurnExample:
        return TurnExample(
            record_id=str(meta.get("record_id", "")).strip(),
            mode=str(meta.get("reply_mode", "")).strip(),
            target_response=str(meta.get("target_answer", "")).strip(),
            history_full=str(meta.get("history_text", "")).strip() or "",
            history_retrieval=str(meta.get("history_text", "")).strip() or "",
            caller_msg=str(meta.get("caller_msg", "")).strip(),
            assistant_reply=str(meta.get("assistant_reply", "")).strip(),
        )

    @staticmethod
    def _char_ngrams(s: str, n: int = 2) -> set:
        s = (s or "").strip()
        if len(s) < n:
            return {s} if s else set()
        return {s[i : i + n] for i in range(len(s) - n + 1)}

    def search(
        self,
        *,
        mode: str,
        scene: str,
        history_query: str,
        caller_msg: str,
        target_answer: str,
        topk: int = 1,
        topn: int = 200,
        alpha_ngram: float = 0.3,
        beta_cluster: float = 0.0,
        gamma_subscene: float = 0.0,
        query_subscene: Optional[str] = None,
        score_threshold: float = 0.78,
        exclude_record_id: Optional[str] = None,
    ) -> List[Tuple[TurnExample, float]]:
        """
        粗召回 + ngram 精排 + 聚类加权 + 子场景加权
        """
        mode = (mode or "").strip()
        scene_category = get_scene_category(scene)

        idxs = self.bucket.get((mode, scene_category), [])
        if not idxs:
            return []

        if exclude_record_id:
            idxs = [i for i in idxs if str(self.metas[i].get("record_id", "")).strip() != exclude_record_id]
            if not idxs:
                return []

        # -------- coarse recall (vector) --------
        hq = to_kb_history_style(history_query)
        q_text = build_embed_text(scene, mode, hq, caller_msg, target_answer)
        q = self.embed_client.embed_one(q_text, record_prefix="query").astype(np.float32)
        q = l2_normalize(q)
        
        # -------- predict cluster using context embedding (optional) --------
        predicted_cluster = None
        if self.cluster_predictor and beta_cluster > 0:
            ctx_text = build_context_text_for_query(history_query, caller_msg, max_turns=3)
            ctx_emb = self.embed_client.embed_one(ctx_text, record_prefix="ctx_query").astype(np.float32)
            ctx_emb = l2_normalize(ctx_emb)
            predicted_cluster = self.cluster_predictor.predict(mode, ctx_emb)

        cand = self.V[idxs]
        cos_scores = cand @ q

        n = min(topn, len(idxs))
        top_local = np.argpartition(-cos_scores, n - 1)[:n]
        top_local = top_local[np.argsort(-cos_scores[top_local])]
        cand_idxs = np.array([idxs[int(j)] for j in top_local], dtype=np.int64)
        cand_cos = cos_scores[top_local].astype(np.float32)

        # -------- rerank: ngram overlap --------
        history_kb = hq.strip()
        q_ng_text = (history_kb + " " + (caller_msg or "") + (" " + (target_answer or "") if mode in MODES_INCLUDE_TARGET_IN_EMBED else "")).strip()
        q_ngr = self._char_ngrams(q_ng_text, 2)

        ngram_scores = []
        for idx in cand_idxs.tolist():
            m = self.metas[idx]
            mh = str(m.get("history_text", "")).strip()
            mc = str(m.get("caller_msg", "")).strip()
            mt = str(m.get("target_answer", "")).strip()

            c_ng_text = (mh + " " + mc + (" " + mt if mode in MODES_INCLUDE_TARGET_IN_EMBED else "")).strip()
            c_ngr = self._char_ngrams(c_ng_text, 2)

            overlap = (len(q_ngr & c_ngr) / max(1, len(q_ngr))) if q_ngr else 0.0
            ngram_scores.append(float(overlap))

        ngram_scores = np.asarray(ngram_scores, dtype=np.float32)

        # -------- base rerank score: (1-alpha)*cos + alpha*ngram --------
        alpha = float(alpha_ngram)
        alpha = max(0.0, min(1.0, alpha))
        base_rerank_scores = (1.0 - alpha) * cand_cos + alpha * ngram_scores
        
        # -------- cluster boost (optional) --------
        beta = float(beta_cluster)
        beta = max(0.0, min(1.0, beta))
        
        cluster_bonus = np.zeros(len(cand_idxs), dtype=np.float32)
        if predicted_cluster is not None and beta > 0:
            for i, idx in enumerate(cand_idxs.tolist()):
                cand_cluster = self.metas[idx].get("context_cluster_id", None)
                if cand_cluster is not None and str(cand_cluster) == predicted_cluster:
                    cluster_bonus[i] = 1.0
        
        # -------- subscene boost (optional, only for 生活 scene) --------
        gamma = float(gamma_subscene)
        gamma = max(0.0, min(1.0, gamma))
        
        # 确保 beta + gamma <= 1
        if beta + gamma > 1.0:
            # 按比例缩放
            total = beta + gamma
            beta = beta / total
            gamma = gamma / total
        
        subscene_bonus = np.zeros(len(cand_idxs), dtype=np.float32)
        if query_subscene and gamma > 0:
            for i, idx in enumerate(cand_idxs.tolist()):
                # 优先从 meta 中读取，如果没有则从 subscene_map 中查找
                cand_subscene = self.metas[idx].get("subscene", None)
                if cand_subscene is None:
                    # 优先用 kb_id 查找（轮次级别）
                    cand_kb_id = str(self.metas[idx].get("kb_id", "")).strip()
                    if cand_kb_id:
                        cand_subscene = self.subscene_map.get(cand_kb_id, None)
                    # 兜底用 record_id 查找（对话级别）
                    if cand_subscene is None:
                        cand_record_id = str(self.metas[idx].get("record_id", "")).strip()
                        cand_subscene = self.subscene_map.get(cand_record_id, None)
                
                if cand_subscene is not None and str(cand_subscene) == query_subscene:
                    subscene_bonus[i] = 1.0
        
        # -------- final rerank score: (1-beta-gamma)*base + beta*cluster + gamma*subscene --------
        rerank_scores = (1.0 - beta - gamma) * base_rerank_scores + beta * cluster_bonus + gamma * subscene_bonus

        # sort by rerank_scores
        order = np.argsort(-rerank_scores)
        out = []
        for j in order:
            score = float(rerank_scores[int(j)])
            if score < score_threshold:
                break
            if len(out) >= topk:
                break
            idx = int(cand_idxs[int(j)])
            out.append((self._meta_to_example(self.metas[idx]), score))
        return out


# =============================================================================
# Part 3: 检索门控机制
# =============================================================================

def build_rag_gating_prompt(
    *,
    scene: str,
    mode: str,
    history_text: str,
    caller_msg: str,
    target_response: str,
) -> str:
    """
    直接问大模型：当前这轮是否"有必要从历史相似对话里检索例子来参考"。
    只让它输出：需要检索 / 不需要检索
    """
    scene = (scene or "").strip() or "（未知场景）"
    mode = (mode or "").strip() or "（未知模式）"
    history_text = (history_text or "").strip() or "（无对话历史）"
    caller_msg = (caller_msg or "").strip() or "（来电者本轮没说话）"
    target_response = (target_response or "").strip() or "（无预设回复）"

    prompt = f"""你是一个电话助理"策略判断助手"，需要帮我判断当前这一轮【通话助理回复】要不要参考"历史相似对话示例"（也就是是否需要做检索式RAG）。

## 背景说明
通话助理是帮机主接听电话的AI助理，它需要在不泄露机主隐私、不替机主做决定、不编造信息的前提下与来电者对话。有些问题如果没有历史相似对话作为参考，模型很容易产生"幻觉"（编造信息、替机主做决定）或泄露隐私。

## 判断规则

### 以下情况【必须检索】（高风险，容易出错）：

1. **容易导致编造信息的问题**：
   - 询问具体事实/状态：如"现在几点了""你在哪""你在家吗""你到了吗""你在干嘛"
   - 询问具体计划/安排：如"你什么时候回来""你今天有空吗""你明天能来吗"
   - 询问具体数量/程度：如"还要多久""等多长时间""有几个"

2. **容易导致替机主做决定的问题**：
   - 征求意见/看法：如"你觉得怎么样""你同意吗""你能接受吗"
   - 请求确认/承诺：如"可以吗""行不行""你能帮我吗""你答应吗"
   - 提出方案让对方选择：如"放门口还是放快递柜""要不要加个微信"

3. **可能泄露机主隐私的问题**：
   - 询问联系方式：如"你的微信是这个手机号吗""能加个微信吗""你微信号多少"
   - 询问地址/位置：如"你家在哪""你住哪个小区""具体地址是什么"
   - 询问个人情况：如"你结婚了吗""你是做什么工作的"

4. **复杂/敏感的对话场景**：
   - 对方情绪激动、投诉抱怨
   - 对方反复追问同一问题
   - 对方提出异议或质疑
   - 对方提出特殊要求或请求

5. **其他需要检索的情况**：
   - 由于ASR识别错误或方言等原因导致对方发言不清晰，无法按常理逻辑清楚理解，需要检索历史相似对话来帮助理解
   - 对方发言较短且不完整（说话不完整、断断续续、含糊不清），需要检索历史相似对话来帮助理解

### 以下情况【不需要检索】（低风险，模板化回复即可）：

1. **简单应答/确认**：
   - 对方表示知道了/好的/收到：如"好的""知道了""收到""行"
   - 对方表示感谢/再见：如"谢谢""好的再见""没事了"
   - 对方简单确认：如"嗯""哦""是的"
   - 对方询问身份信息：如"你是XXX吗""你是谁"

2. **对方主动提供信息**（助理只需记录转告）：
   - 对方告知具体信息：如"我是XXX快递""您的快递到了""外卖放门口了"
   - 对方说明来意：如"我找XXX""我是他朋友"

3. **长时间没有应答**：
   - 对方沉默或无应答

## 当前对话信息

【场景】：
{scene}

【当前通话模式】（由上游模型给出）：
{mode}

【对话历史】（本轮之前的内容，仅供你参考）：
{history_text}

【机主预设信息/指定回复】（如果有的话）：
{target_response}

【来电者当前发言】（你要针对这句话来判断要不要检索）：
{caller_msg}

## 输出要求（非常重要）
请严格按以下格式输出（两行，先理由后决策）：
理由：[简要说明判断依据，不超过20字]
决策：需要检索 或 不需要检索

示例1：
理由：对方询问具体时间，容易产生幻觉
决策：需要检索

示例2：
理由：对方简单确认收到，模板化回复即可
决策：不需要检索
"""
    return prompt


def decide_use_rag(
    *,
    scene: str,
    mode: str,
    history_text: str,
    caller_msg: str,
    target_response: str,
    no_retrieval_modes: set,
    enable_model_gating: bool = True,
) -> Tuple[bool, str]:
    """
    检索门控决策函数：
      - 部分模式硬规则直接关掉
      - 其余可选交给大模型判断
    
    Args:
        no_retrieval_modes: 硬规则不开启检索的模式集合
        enable_model_gating: 是否启用大模型判断（False则硬规则之外的模式一律开启检索）
    
    Returns:
        (use_rag, reason)
    """
    mode = (mode or "").strip()

    # 1) 模式硬规则：指定模式一律不开检索
    if mode in no_retrieval_modes:
        return False, f"[模式硬规则] {mode}模式不检索"

    # 2) 如果不启用模型门控，硬规则之外的模式一律开启检索
    if not enable_model_gating:
        return True, f"[默认开启] 非硬规则模式"

    # 3) 其他模式 → 交给大模型决定
    prompt = build_rag_gating_prompt(
        scene=scene,
        mode=mode,
        history_text=history_text,
        caller_msg=caller_msg,
        target_response=target_response,
    )

    try:
        raw = call_model(prompt)
    except Exception as e:
        # 出错兜底为"开启检索"，避免整个流程挂掉
        print(f"[WARN] llm rag gating failed: {e}")
        return True, f"[模型异常] 模型调用失败，默认开启"

    if not isinstance(raw, str):
        raw = str(raw)
    ans = raw.strip()

    # 解析决策和理由
    decision = None
    reason = ""
    
    # 尝试解析"决策：xxx"和"理由：xxx"格式
    decision_match = re.search(r"决策\s*[:：]\s*(需要检索|不需要检索)", ans)
    reason_match = re.search(r"理由\s*[:：]\s*(.+?)(?:\n|$)", ans)
    
    if decision_match:
        decision = decision_match.group(1)
    if reason_match:
        reason = reason_match.group(1).strip()
    
    # 如果没有解析到格式化的决策，做兜底解析
    if decision is None:
        if "需要检索" in ans and "不需要检索" not in ans:
            decision = "需要检索"
            reason = reason or "模型判断需要"
        elif "不需要检索" in ans:
            decision = "不需要检索"
            reason = reason or "模型判断不需要"
        elif "需要" in ans and "不" not in ans:
            decision = "需要检索"
            reason = reason or "模型判断需要(兜底解析)"
        else:
            # 模型没严格遵守协议时的兜底：默认开启检索
            decision = "需要检索"
            reason = "模型输出不清晰，默认开启"
    
    use_rag = (decision == "需要检索")
    # 返回带前缀的理由，方便统计区分来源
    full_reason = f"[模型判断] {reason}"
    return use_rag, full_reason


# =============================================================================
# Part 4: 辅助函数
# =============================================================================

def strip_hang_token(text: str) -> str:
    s = (text or "").replace("本轮挂断", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def infer_hangup_from_reply(reply: str) -> str:
    return "是" if "本轮挂断" in (reply or "") else "否"


_HANG_RE = re.compile(r"挂断\s*[:：]\s*(是|否)")
_REPLY_RE = re.compile(r"回复\s*[:：]\s*(.*)", re.DOTALL)


def postprocess_zhijiechuanda_output(raw: str) -> str:
    """解析直接传达模式的结构化输出，只提取回复内容"""
    text = (raw or "").strip()
    m = _REPLY_RE.search(text)
    if m:
        return m.group(1).strip()
    # fallback: 去掉"对方已完成..."那行，返回剩余内容
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    filtered = [ln for ln in lines if not ln.startswith("对方已完成")]
    return " ".join(filtered).strip() if filtered else text


def postprocess_shouwei_output(raw: str) -> Tuple[str, str]:
    text = (raw or "").strip()

    hang = None
    m = _HANG_RE.search(text)
    if m:
        hang = m.group(1)

    reply = None
    m2 = _REPLY_RE.search(text)
    if m2:
        reply = m2.group(1).strip()
        reply = re.split(r"\n\s*挂断\s*[:：]", reply, maxsplit=1)[0].strip()

    if not reply:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        filtered = []
        for ln in lines:
            if ln.startswith("是否已向对方确认"):
                continue
            if ln.startswith("来电者最新一句是否"):
                continue
            if re.match(r"^挂断\s*[:：]", ln):
                continue
            ln = re.sub(r"^回复\s*[:：]\s*", "", ln).strip()
            filtered.append(ln)
        reply = " ".join(filtered).strip()

    if hang not in ("是", "否"):
        hang = "是" if "本轮挂断" in reply else "否"

    reply = reply.replace("本轮挂断", "").strip()
    reply = re.sub(r"\s+", " ", reply).strip()
    return reply, hang


def build_fewshot_blocks(mode: str, retrieved: List[Tuple[TurnExample, float]]) -> List[str]:
    if not retrieved:
        return []

    blocks = []
    for k, (ex, score) in enumerate(retrieved, start=1):
        extra = ""
        if mode in SHOW_TARGET_IN_FEWSHOT_MODES:
            extra = f"【示例指定信息】{ex.target_response}\n"

        cleaned_ex_reply = strip_hang_token(ex.assistant_reply)

        if mode == "收尾":
            hang = infer_hangup_from_reply(ex.assistant_reply)
            ex_reply = f"{cleaned_ex_reply}\n挂断: {hang}"
        else:
            ex_reply = cleaned_ex_reply

        blocks.append(
            f"【相似示例{k}（仅供参考表达方式，不要照抄内容）】\n"
            f"（score={score:.3f}）\n"
            f"{extra}"
            f"【示例对话历史】\n{ex.history_full}\n"
            f"【示例来电者最新一句】{ex.caller_msg}\n"
            f"【示例助理回复】\n{ex_reply}\n"
            f"【示例结束】"
        )

    return blocks


def build_fewshot_block(mode: str, retrieved: List[Tuple[TurnExample, float]]) -> str:
    blocks = build_fewshot_blocks(mode, retrieved)
    if not blocks:
        return ""
    return "\n".join(blocks) + "\n\n"


# =============================================================================
# Part 5: 数据格式转换
# =============================================================================

def detect_format(sample: Dict[str, Any]) -> str:
    if isinstance(sample.get("conversation"), list):
        return "synthetic"
    return "unknown"


def to_internal(sample: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    fmt = detect_format(sample)
    if fmt == "synthetic":
        internal = dict(sample)
        internal["conversation_id"] = internal.get("conversation_id", internal.get("record_id", ""))
        internal.setdefault("trigger_query", "")
        internal.setdefault("target_response", "")
        internal.setdefault("preset_type", "无预设")
        internal.setdefault("call_reason", "")
        internal.setdefault("scene", "")
        return internal, fmt

    return dict(sample), fmt


def write_back(original: Dict[str, Any], internal: Dict[str, Any], fmt: str) -> Dict[str, Any]:
    if fmt == "synthetic":
        return internal

    return original


def fmt_history_full(conv: List[Dict[str, Any]], end_exclusive: int) -> str:
    lines = []
    for t in conv[:end_exclusive]:
        role = str(t.get("role", "")).strip()
        content = str(t.get("content", "")).strip()
        lines.append(f"{role}：{content}")
    return "\n".join(lines) if lines else "（无）"


def fmt_history_last(conv: List[Dict[str, Any]], end_exclusive: int, max_utts: int = 8) -> str:
    slice_ = conv[:end_exclusive]
    if not slice_:
        return ""
    slice_ = slice_[-max_utts:]
    lines = []
    for t in slice_:
        role = str(t.get("role", "")).strip()
        content = str(t.get("content", "")).strip()
        lines.append(f"{role}：{content}")
    return "\n".join(lines) if lines else ""


def find_latest_caller_msg(conv: List[Dict[str, Any]], user_turn_idx: int) -> str:
    for j in range(user_turn_idx - 1, -1, -1):
        if str(conv[j].get("role", "")).strip() != "通话助理":
            return str(conv[j].get("content", "")).strip()
    return ""


def get_record_id(sample: Dict[str, Any]) -> str:
    return str(sample.get("conversation_id", sample.get("record_id", ""))).strip()


def collect_done_record_ids(output_jsonl: str) -> set:
    """从已有输出中收集已完成样本 ID，用于断点续跑。"""
    done = set()
    if not output_jsonl or not os.path.exists(output_jsonl):
        return done

    with open(output_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
            except Exception:
                continue
            rid = get_record_id(sample)
            if rid:
                done.add(rid)
    return done


# =============================================================================
# Part 6: 主流程
# =============================================================================

def build_prompt_without_rag(
    internal_sample: Dict[str, Any],
    conv: List[Dict[str, Any]],
    user_turn_idx: int,
    mode: str,
) -> str:
    """不使用检索时的 prompt 构建"""
    preset_type = str(internal_sample.get("preset_type", "")) or "无预设"
    trigger_query = str(internal_sample.get("trigger_query", "")) or "（无）"
    target_response = str(internal_sample.get("target_response", "")).strip() or "（无）"
    scene = str(internal_sample.get("scene", ""))

    history_text = fmt_history_full(conv, user_turn_idx - 1)
    caller_msg = find_latest_caller_msg(conv, user_turn_idx)
    role_pos = build_role_positioning(scene)

    base_prompt = REPLY_PROMPTS[mode].format(
        common=COMMON_RULES,
        role_positioning=role_pos + "\n" if role_pos else "",
        preset_type=preset_type,
        trigger_query=trigger_query,
        target_response=target_response,
        history_text=history_text,
        caller_msg=caller_msg,
    )
    return base_prompt


def build_prompt_with_rag(
    internal_sample: Dict[str, Any],
    conv: List[Dict[str, Any]],
    user_turn_idx: int,
    mode: str,
    retriever: VectorKBRetriever,
    topk: int = 1,
    max_utts: int = 6,
    exclude_self: bool = False,
    topn: int = 200,
    alpha_ngram: float = 0.3,
    beta_cluster: float = 0.0,
    gamma_subscene: float = 0.0,
    score_threshold: float = 0.78,
    query_subscene: Optional[str] = None,
) -> Tuple[str, List[str], int, Optional[str]]:
    """
    Returns:
        (prompt, fewshot_list, topk, subscene) 其中 fewshot_list 是每个 few-shot 示例的文本列表，
        topk 是请求的数量（用于填充空字段），subscene 是识别到的子场景（仅生活场景）
    """
    preset_type = str(internal_sample.get("preset_type", "")) or "无预设"
    trigger_query = str(internal_sample.get("trigger_query", "")) or "（无）"
    target_response = str(internal_sample.get("target_response", "")).strip() or "（无）"

    history_text = fmt_history_full(conv, user_turn_idx-1)  # prompt 用
    caller_msg = find_latest_caller_msg(conv, user_turn_idx)

    # 检索用短历史（重点：空历史返回 ""）
    history_query = fmt_history_last(conv, user_turn_idx-1, max_utts=max_utts)

    scene = str(internal_sample.get("scene", "")).strip()
    exclude_id = get_record_id(internal_sample) if exclude_self else None

    retrieved = retriever.search(
        mode=mode,
        scene=scene,
        history_query=history_query,
        caller_msg=caller_msg,
        target_answer=target_response,
        topk=topk,
        topn=topn,
        alpha_ngram=alpha_ngram,
        beta_cluster=beta_cluster,
        gamma_subscene=gamma_subscene,
        query_subscene=query_subscene,
        score_threshold=score_threshold,
        exclude_record_id=exclude_id,
    )

    fewshot_list = build_fewshot_blocks(mode, retrieved)
    fewshot = build_fewshot_block(mode, retrieved)

    role_pos = build_role_positioning(scene)
    base_prompt = REPLY_PROMPTS[mode].format(
        common=COMMON_RULES,
        role_positioning=role_pos + "\n" if role_pos else "",
        preset_type=preset_type,
        trigger_query=trigger_query,
        target_response=target_response,
        history_text=history_text,
        caller_msg=caller_msg,
    )
    return fewshot + base_prompt, fewshot_list, topk, query_subscene


def generate_file(
    kb_meta_jsonl: str,
    kb_vectors_npy: str,
    input_jsonl: str,
    output_jsonl: str,
    embed_url: str,
    embed_model: str,
    embed_api_key: str = "",
    topk: int = 1,
    max_utts: int = 6,
    exclude_self: bool = False,
    topn: int = 200,
    alpha_ngram: float = 0.3,
    beta_cluster: float = 0.0,
    gamma_subscene: float = 0.0,
    score_threshold: float = 0.78,
    cluster_centroids_path: Optional[str] = None,
    subscene_jsonl: Optional[str] = None,
    no_retrieval_modes: Optional[set] = None,
    enable_model_gating: bool = False,
):
    # 设置默认不检索的模式
    if no_retrieval_modes is None:
        no_retrieval_modes = DEFAULT_NO_RETRIEVAL_MODES
    
    embed_client = EmbeddingClient(
        base_url=embed_url,
        api_key=embed_api_key,
        model=embed_model,
        timeout=60,
        max_retries=3,
    )
    
    # 只有当存在需要检索的模式时才初始化 retriever
    retriever = None
    if enable_model_gating or (VALID_MODES - no_retrieval_modes):
        retriever = VectorKBRetriever(
            meta_jsonl=kb_meta_jsonl,
            vectors_npy=kb_vectors_npy,
            embed_client=embed_client,
            cluster_centroids_path=cluster_centroids_path if beta_cluster > 0 else None,
            subscene_jsonl=subscene_jsonl if gamma_subscene > 0 else None,
        )
    
    mode_predictor = ReplyModePredictor()
    
    print(f"[INFO] 硬规则不检索的模式: {no_retrieval_modes if no_retrieval_modes else '无'}")
    print(f"[INFO] 启用大模型门控: {enable_model_gating}")

    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)

    # 统计信息
    stats = {
        "total_assistant_turns": 0,
        "rag_on": 0,
        "rag_off_by_mode": 0,
        "rag_off_by_model": 0,
        "rag_on_by_model": 0,
        "rag_on_default": 0,
    }
    
    # 耗时统计（累计）
    time_stats = {
        "mode_predict": 0.0,
        "mode_predict_count": 0,
        "rag_gating": 0.0,
        "rag_gating_count": 0,
        "subscene": 0.0,
        "subscene_count": 0,
        "rag_search": 0.0,
        "rag_search_count": 0,
        "generate": 0.0,
        "total": 0.0,
    }
    
    done_ids = collect_done_record_ids(output_jsonl)
    if done_ids:
        print(f"[INFO] 断点续跑：已完成 {len(done_ids)} 条，将自动跳过")

    overall_start = time.time()

    with open(input_jsonl, "r", encoding="utf-8") as fin, open(output_jsonl, "a", encoding="utf-8") as fout:
        line_count = 0
        for raw in tqdm(fin, desc="generating"):
            line_count += 1
            line = raw.strip()
            if not line:
                continue

            original = json.loads(line)
            original_id = str(original.get("conversation_id", original.get("record_id", ""))).strip()
            if original_id and original_id in done_ids:
                continue

            internal, fmt = to_internal(original)

            conv = internal.get("conversation", [])
            if fmt == "unknown" or not isinstance(conv, list):
                fout.write(json.dumps(original, ensure_ascii=False) + "\n")
                continue

            scene = str(internal.get("scene", "")).strip()
            trigger_query = str(internal.get("trigger_query", "")) or ""
            target_response = str(internal.get("target_response", "")).strip() or ""
            preset_type = get_preset_type(scene, trigger_query, target_response)
            internal["preset_type"] = preset_type

            # 用于追踪进度（避免重复调用）
            is_conveyed = 0

            for i, t in enumerate(conv):
                if t.get("role") != "通话助理":
                    continue

                stats["total_assistant_turns"] += 1

                # 构建截至当前来电方发言的上下文
                context_until_caller = []
                caller_msg = ""
                for j in range(i):
                    context_until_caller.append(conv[j])
                # 找最近的来电方发言
                for j in range(i - 1, -1, -1):
                    if conv[j].get("role") != "通话助理":
                        caller_msg = conv[j].get("content", "")
                        break

                # ========== 纯规则处理：长时间没有应答（完全跳过模型预测链路）==========
                NO_RESPONSE_PATTERNS = ["(长时间没有应答)", "（长时间没有应答）", "(长时间无应答)", "（长时间无应答）"]
                is_no_response = any(p in (caller_msg or "") for p in NO_RESPONSE_PATTERNS)
                
                if is_no_response:
                    # 统计连续无应答次数（循环会从 conv[i-1] 即当前来电者轮开始计数）
                    consecutive_no_response = 0
                    for j in range(i - 1, -1, -1):
                        prev_turn = conv[j]
                        if prev_turn.get("role") == "通话助理":
                            continue
                        prev_content = prev_turn.get("content", "")
                        if any(p in prev_content for p in NO_RESPONSE_PATTERNS):
                            consecutive_no_response += 1
                        else:
                            break
                    
                    # 回复池
                    CONFIRM_ONLINE_REPLIES = [
                        "您还在听吗？",
                        "喂？还在吗？",
                        "您还在线吗？",
                        "能听到我说话吗？",
                        "喂，您还在吗？",
                        "您能听到我吗？",
                    ]
                    HANGUP_REPLIES = [
                        "看来暂时联系不上您了，先不打扰啦",
                        "您这边好像不太方便，我先挂了哈",
                        "那我先挂了，有事您再打过来",
                        "一直听不到您说话，先这样吧",
                        "联系不上您，先挂断了哈",
                    ]
                    
                    if consecutive_no_response >= 3:
                        # 连续3次及以上：挂断
                        rule_reply = random.choice(HANGUP_REPLIES)
                        rule_hangup = "是"
                    else:
                        # 连续不足3次：确认是否在线，不挂断
                        rule_reply = random.choice(CONFIRM_ONLINE_REPLIES)
                        rule_hangup = "否"
                    
                    # 直接填充结果，跳过整个预测链路
                    t["predicted_mode"] = "收尾"
                    t["is_conflict"] = 0
                    t["is_conveyed"] = is_conveyed
                    t["is_match"] = 0
                    t["use_rag"] = False
                    t["rag_reason"] = f"[规则处理] 长时间没有应答（连续{consecutive_no_response}次）"
                    t["model_reply"] = rule_reply
                    t["hang_up"] = rule_hangup
                    t["time_mode_predict"] = 0.0
                    t["time_rag_gating"] = 0.0
                    t["time_subscene"] = 0.0
                    t["time_rag_search"] = 0.0
                    t["time_generate"] = 0.0
                    t["time_total"] = 0.0
                    for idx in range(1, topk + 1):
                        t[f"fewshot_{idx}"] = ""
                    continue  # 跳过后续的模型预测链路
                
                # ========== 正常流程：模型预测链路 ==========
                
                # Step 1: 预测回复模式
                t1_start = time.time()
                prediction = mode_predictor.predict(
                    context_until_caller=context_until_caller,
                    scene=scene,
                    trigger_query=trigger_query,
                    target_response=target_response,
                    preset_type=preset_type,
                    caller_msg=caller_msg,
                    is_conveyed=is_conveyed if is_conveyed == 1 else None,
                )
                predicted_mode, is_conflict, is_conveyed, is_match = prediction[:4]
                matched_burst_idx = prediction[4] if len(prediction) > 4 else -1
                intent_related_idx = prediction[5] if len(prediction) > 5 else -1
                t1_end = time.time()
                time_mode_predict = t1_end - t1_start
                time_stats["mode_predict"] += time_mode_predict
                time_stats["mode_predict_count"] += 1

                t["predicted_mode"] = predicted_mode
                t["is_conflict"] = is_conflict
                t["is_conveyed"] = is_conveyed
                t["is_match"] = is_match
                t["matched_burst_idx"] = matched_burst_idx
                t["intent_related_idx"] = intent_related_idx

                if predicted_mode not in VALID_MODES:
                    predicted_mode = "协商"  # 兜底

                # Step 2: 检索门控 - 判断是否需要检索
                t2_start = time.time()
                history_text_for_gating = fmt_history_full(conv, i - 1)
                
                use_rag, rag_reason = decide_use_rag(
                    scene=scene,
                    mode=predicted_mode,
                    history_text=history_text_for_gating,
                    caller_msg=caller_msg,
                    target_response=target_response,
                    no_retrieval_modes=no_retrieval_modes,
                    enable_model_gating=enable_model_gating,
                )
                t2_end = time.time()
                time_rag_gating = t2_end - t2_start
                time_stats["rag_gating"] += time_rag_gating
                time_stats["rag_gating_count"] += 1
                
                # 记录门控结果
                t["use_rag"] = use_rag
                t["rag_reason"] = rag_reason
                
                # 统计
                if use_rag:
                    stats["rag_on"] += 1
                    if "[模型判断]" in rag_reason:
                        stats["rag_on_by_model"] += 1
                    elif "[默认开启]" in rag_reason:
                        stats["rag_on_default"] += 1
                else:
                    if "[模式硬规则]" in rag_reason:
                        stats["rag_off_by_mode"] += 1
                    elif "[模型判断]" in rag_reason:
                        stats["rag_off_by_model"] += 1

                # Step 3a: 子场景预测（仅开启 RAG 的生活场景）
                t_sub_start = time.time()
                subscene = None
                if use_rag and gamma_subscene > 0 and normalize_scene(scene) == "生活":
                    history_text_for_sub = fmt_history_full(conv, i - 1)
                    subscene = classify_subscene_for_life(history_text_for_sub, caller_msg)
                t_sub_end = time.time()
                time_subscene = t_sub_end - t_sub_start
                time_stats["subscene"] += time_subscene
                if subscene is not None:
                    time_stats["subscene_count"] += 1

                # Step 3b: 根据门控结果构建 prompt + RAG检索
                t3_start = time.time()
                if use_rag:
                    prompt, fewshot_list, requested_topk, subscene = build_prompt_with_rag(
                        internal, conv, i, predicted_mode, retriever,
                        topk=topk,
                        max_utts=max_utts,
                        exclude_self=exclude_self,
                        topn=topn,
                        alpha_ngram=alpha_ngram,
                        beta_cluster=beta_cluster,
                        gamma_subscene=gamma_subscene,
                        score_threshold=score_threshold,
                        query_subscene=subscene,
                    )
                else:
                    prompt = build_prompt_without_rag(internal, conv, i, predicted_mode)
                    fewshot_list = []
                    requested_topk = topk
                t3_end = time.time()
                time_rag_search = t3_end - t3_start
                time_stats["rag_search"] += time_rag_search
                if use_rag:
                    time_stats["rag_search_count"] += 1

                # Step 4: 生成回复
                # 注：长时间没有应答的情况已在前面用规则处理并continue，不会进入此处
                t4_start = time.time()
                raw_reply = call_model(prompt)
                t4_end = time.time()
                time_generate = t4_end - t4_start
                time_stats["generate"] += time_generate
                
                # 保存本轮耗时信息
                t["time_mode_predict"] = round(time_mode_predict, 3)
                t["time_rag_gating"] = round(time_rag_gating, 3)
                t["time_subscene"] = round(time_subscene, 3)
                t["time_rag_search"] = round(time_rag_search, 3)
                t["time_generate"] = round(time_generate, 3)
                t["time_total"] = round(time_mode_predict + time_rag_gating + time_subscene + time_rag_search + time_generate, 3)

                if predicted_mode == "收尾":
                    clean_reply, hang = postprocess_shouwei_output(raw_reply)
                    t["model_reply"] = clean_reply
                    t["hang_up"] = hang
                elif predicted_mode == "直接传达":
                    t["model_reply"] = raw_reply
                    t["hang_up"] = "否"
                else:
                    t["model_reply"] = (raw_reply or "").strip()
                    t["hang_up"] = "否"
                
                for idx in range(1, requested_topk + 1):
                    if idx <= len(fewshot_list):
                        t[f"fewshot_{idx}"] = fewshot_list[idx - 1].strip()
                    else:
                        t[f"fewshot_{idx}"] = ""
                
                # 保存子场景（仅生活场景）
                if subscene:
                    t["subscene"] = subscene

            out_obj = write_back(original, internal, fmt)
            fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
    
    # 计算总耗时
    overall_end = time.time()
    time_stats["total"] = overall_end - overall_start
    
    # 打印统计信息
    print("\n" + "=" * 60)
    print("📊 检索门控统计：")
    print("=" * 60)
    total = stats['total_assistant_turns']
    print(f"  总助理轮次：{total}")
    print(f"  开启检索：{stats['rag_on']} ({stats['rag_on']/max(1,total)*100:.1f}%)")
    if enable_model_gating:
        print(f"    - 大模型判断开启：{stats['rag_on_by_model']}")
    else:
        print(f"    - 默认开启（非硬规则模式）：{stats['rag_on_default']}")
    rag_off_total = stats['rag_off_by_mode'] + stats['rag_off_by_model']
    print(f"  关闭检索：{rag_off_total} ({rag_off_total/max(1,total)*100:.1f}%)")
    print(f"    - 模式硬规则关闭：{stats['rag_off_by_mode']}")
    if enable_model_gating:
        print(f"    - 大模型判断关闭：{stats['rag_off_by_model']}")
    print("=" * 60)
    
    # 打印耗时统计
    print("\n" + "=" * 60)
    print("⏱️ 耗时统计：")
    print("=" * 60)
    mp_n = time_stats['mode_predict_count']
    print(f"  模式预测总耗时：{time_stats['mode_predict']:.2f}s"
          f" ({time_stats['mode_predict']/max(1,total):.3f}s/全部轮,"
          f" {time_stats['mode_predict']/max(1,mp_n):.3f}s/参与轮,"
          f" 参与{mp_n}轮)")
    rg_n = time_stats['rag_gating_count']
    print(f"  检索门控总耗时：{time_stats['rag_gating']:.2f}s"
          f" ({time_stats['rag_gating']/max(1,total):.3f}s/全部轮,"
          f" {time_stats['rag_gating']/max(1,rg_n):.3f}s/参与轮,"
          f" 参与{rg_n}轮)")
    sub_n = time_stats['subscene_count']
    print(f"  子场景预测总耗时：{time_stats['subscene']:.2f}s"
          f" ({time_stats['subscene']/max(1,total):.3f}s/全部轮,"
          f" {time_stats['subscene']/max(1,sub_n):.3f}s/参与轮,"
          f" 参与{sub_n}轮)")
    rs_n = time_stats['rag_search_count']
    print(f"  RAG检索总耗时：{time_stats['rag_search']:.2f}s"
          f" ({time_stats['rag_search']/max(1,total):.3f}s/全部轮,"
          f" {time_stats['rag_search']/max(1,rs_n):.3f}s/参与轮,"
          f" 参与{rs_n}轮)")
    print(f"  生成回复总耗时：{time_stats['generate']:.2f}s ({time_stats['generate']/max(1,total):.3f}s/轮)")
    print("-" * 60)
    processing_total = time_stats['mode_predict'] + time_stats['rag_gating'] + time_stats['subscene'] + time_stats['rag_search'] + time_stats['generate']
    print(f"  处理阶段合计：{processing_total:.2f}s ({processing_total/max(1,total):.3f}s/轮)")
    print(f"  实际总耗时：{time_stats['total']:.2f}s")
    print(f"  其他开销：{time_stats['total'] - processing_total:.2f}s（IO、初始化等）")
    print("=" * 60)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--kb_meta", default="./data/RAG_kb/meta_context_clustered.jsonl", help="向量KB meta.jsonl（需包含cluster_id字段以启用聚类加权）")
    ap.add_argument("--kb_vec", default="./data/RAG_kb/vectors.npy", help="向量KB vectors.npy")

    ap.add_argument("--embed_url", default=os.environ.get("EMBED_URL", ""), help="文本向量化服务地址（建议用环境变量 EMBED_URL 注入）")
    ap.add_argument("--embed_model", default=os.environ.get("EMBED_MODEL", ""), help="向量化模型名")
    ap.add_argument("--embed_api_key", default=os.environ.get("EMBED_API_KEY", ""), help="向量化服务鉴权密钥（建议用环境变量 EMBED_API_KEY 注入）")

    ap.add_argument("--input", default="./data/testset/raw_test.jsonl", help="待生成 jsonl")
    ap.add_argument("--output", default="./data/results/full_method.jsonl", help="输出 jsonl")

    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max_utts", type=int, default=6)

    ap.add_argument("--exclude_self", default=True,
                    help="开启后：检索时排除同 record_id 样本（不把自己当few-shot）")

    ap.add_argument("--topn", type=int, default=200, help="向量粗召回候选数")
    ap.add_argument("--alpha_ngram", type=float, default=0.3, help="ngram overlap 权重 (1-alpha)*cos + alpha*ngram")
    ap.add_argument("--beta_cluster", type=float, default=0.35, 
                    help="聚类加权权重，0表示不启用。用当前上下文 embedding 预测簇，然后给同簇样本加权。"
                         "最终分数=(1-beta-gamma)*[(1-alpha)*cos+alpha*ngram] + beta*cluster + gamma*subscene")
    ap.add_argument("--cluster_centroids", default="./data/RAG_kb/context_cluster_centroids.json",
                    help="上下文聚类中心文件（context_cluster_centroids.json），启用 beta_cluster>0 时需要")
    ap.add_argument("--gamma_subscene", type=float, default=0.2,
                    help="子场景加权权重，0表示不启用。仅用于【生活】场景，从10个子场景中识别"
                         "（无应答/咨询/中断/通知/闲聊/催促/确认/推销/拒绝/投诉），"
                         "然后给相同子场景的样本加权。最终分数=(1-beta-gamma)*base + beta*cluster + gamma*subscene")
    ap.add_argument("--subscene_jsonl", default="./data/RAG_kb/scene_生活_turn_level.jsonl",
                    help="生活场景子场景标注文件（支持轮次级别的kb_id或对话级别的record_id），启用gamma_subscene>0时需要")
    ap.add_argument("--score_threshold", type=float, default=0, help="精排分数阈值，只保留 >= 该值的结果")

    # 检索门控参数
    ap.add_argument("--no_retrieval_modes", type=str, default="直接传达,收尾",
                    help="硬规则不使用检索的模式，用逗号分隔。默认：直接传达,收尾")
    ap.add_argument("--enable_model_gating", default=True,
                    help="启用大模型判断是否需要检索（对硬规则之外的模式生效）")

    args, _ = ap.parse_known_args()
    
    # 解析不检索的模式
    no_retrieval_modes = set()
    if args.no_retrieval_modes:
        for m in args.no_retrieval_modes.split(","):
            m = m.strip()
            if m and m in VALID_MODES:
                no_retrieval_modes.add(m)
    
    print("\n" + "=" * 60)
    print("📋 检索门控配置：")
    print("=" * 60)
    print(f"  硬规则不检索模式：{no_retrieval_modes if no_retrieval_modes else '无'}")
    print(f"  启用大模型门控：{args.enable_model_gating}")
    print("=" * 60 + "\n")

    generate_file(
        kb_meta_jsonl=args.kb_meta,
        kb_vectors_npy=args.kb_vec,
        input_jsonl=args.input,
        output_jsonl=args.output,
        embed_url=args.embed_url,
        embed_model=args.embed_model,
        embed_api_key=args.embed_api_key,
        topk=args.topk,
        max_utts=args.max_utts,
        exclude_self=args.exclude_self,
        topn=args.topn,
        alpha_ngram=args.alpha_ngram,
        beta_cluster=args.beta_cluster,
        gamma_subscene=args.gamma_subscene,
        score_threshold=args.score_threshold,
        cluster_centroids_path=args.cluster_centroids,
        subscene_jsonl=args.subscene_jsonl,
        no_retrieval_modes=no_retrieval_modes,
        enable_model_gating=args.enable_model_gating,
    )


if __name__ == "__main__":
    main()
