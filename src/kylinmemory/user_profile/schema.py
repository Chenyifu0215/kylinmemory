"""Profile taxonomy derived from user_profile.md."""

from dataclasses import dataclass
from typing import Literal

Lifecycle = Literal["static", "dynamic", "boundary"]


@dataclass(frozen=True)
class FieldDefinition:
    path: str
    description: str
    lifecycle: Lifecycle
    half_life_days: int | None = None


"""用户画像字段定义。

设计原则：
1. 父级路径仅作为命名空间，不再同时保存父字段和子字段，避免重复与冲突。
2. FieldDefinition 的第三个参数继续兼容现有的 static / dynamic / boundary。
3. 信息的来源、置信度、作用域、状态和时间不编码进字段路径，统一由记录元数据承载。
4. 目标、需求、偏好、任务和权限尽量使用结构化条目，避免为每个类别无限增加字段。
5. 不默认建立性别、政治立场、宗教、收入、疾病诊断等敏感画像字段。
"""




# 对现有三类 FieldDefinition 的统一解释。
FIELD_TYPE_SEMANTICS = {
    "static": "相对稳定、可随新信息更新的事实和长期目标",
    "dynamic": "任务、近期兴趣或可能变化的偏好；应结合 TTL 和 last_seen_at 更新",
    "boundary": "用户授权、隐私或行动政策；默认持续到用户撤销，不使用普通 TTL 自动过期",
}


FIELDS = (
    # ============================================================
    # 一、相对稳定的用户事实与长期信息
    # ============================================================

    # ------------------------------------------------------------
    # 1. 基本身份
    # ------------------------------------------------------------
    FieldDefinition(
        "basic.preferred_name",
        "用户希望被如何称呼，包括姓名、昵称或称谓；仅记录用户明确提供的信息",
        "static",
    ),
    FieldDefinition(
        "basic.age",
        "用户明确提供的年龄、年龄段或出生年份；不要根据职业、外貌或其他信息推断",
        "static",
    ),
    FieldDefinition(
        "basic.languages",
        (
            "用户掌握、常用或偏好的语言及熟练程度；条目应将语言、熟练程度和使用场景"
            "绑定在一起，避免与技能字段重复"
        ),
        "static",
    ),
    FieldDefinition(
        "basic.education",
        "用户明确提供的教育背景，包括学历、专业、学校类型和当前学习阶段",
        "static",
    ),

    # ------------------------------------------------------------
    # 2. 职业与学习状态
    # ------------------------------------------------------------
    FieldDefinition(
        "occupation.status",
        (
            "用户当前主要职业或学习状态，例如在校、就业、自雇、创业、待业、退休、休假；"
            "允许多个同时存在的状态，每个状态应带有效时间"
        ),
        "static",
    ),
    FieldDefinition(
        "occupation.title",
        "用户明确提供的职位、岗位、职业名称或业务身份，例如程序员、高校教师、店主",
        "static",
    ),
    FieldDefinition(
        "occupation.organization",
        "用户明确提供的学校、公司或组织；只在任务需要时记录，并遵守敏感组织信息边界",
        "static",
    ),

    # ------------------------------------------------------------
    # 3. 常用设备与软件
    # ------------------------------------------------------------
    FieldDefinition(
        "ecosystem.devices",
        "用户长期使用的电脑、手机、平板等计算设备",
        "static",
    ),
    FieldDefinition(
        "ecosystem.operating_systems",
        "用户常用操作系统、版本和设备对应关系，例如 macOS、Windows、Linux、iOS、Android",
        "static",
    ),
    FieldDefinition(
        "ecosystem.software",
        "用户长期使用的软件名称列表，单项增删用 append/remove，忽略临时使用或仅提及的软件",
        "static",
    ),

    # ------------------------------------------------------------
    # 4. 家人、朋友与宠物
    # 父路径 life.relations 仅作为命名空间，不单独存储。
    # ------------------------------------------------------------
    FieldDefinition(
        "life.relations.family",
        (
            "用户明确提供的家庭成员或伴侣关系，可附明确对应到该成员的长期照护责任。只记录必要事实，"
            "不得根据同住、子女或称谓推断婚姻状态"
        ),
        "static",
    ),
    FieldDefinition(
        "life.relations.friends",
        "用户明确提及的长期朋友关系，可附明确对应的照护责任。不要仅凭同事、室友或邻居身份推断友谊",
        "static",
    ),
    FieldDefinition(
        "life.relations.pets",
        "用户饲养的宠物，包括种类、名字、年龄和明确对应到该宠物的照护需求",
        "static",
    ),

    # ------------------------------------------------------------
    # 5. 居住环境
    # ------------------------------------------------------------
    FieldDefinition(
        "life.residence.country_region",
        "用户当前长期居住或主要生活的国家、地区；与家乡、国籍和临时旅行地点区分",
        "static",
    ),
    FieldDefinition(
        "life.residence.city",
        "用户长期居住的城市，仅记录城市名，排除临时停留地、区县、地址和坐标",
        "static",
    ),

    # ------------------------------------------------------------
    # 6. 生活方式
    # ------------------------------------------------------------
    FieldDefinition(
        "life.lifestyle.diet",
        (
            "用户相对稳定的口味、饮食结构、忌口、过敏、素食或宗教饮食要求；"
            "健康和宗教相关信息应按敏感信息处理"
        ),
        "static",
    ),
    FieldDefinition(
        "life.lifestyle.routines",
        "稳定的作息、空闲时间、运动和其他日常习惯列表，单项更新保留其他习惯。排除出行、通勤和消费偏好，不推断疾病",
        "static",
    ),

    # ------------------------------------------------------------
    # 7. 知识与技能
    # ------------------------------------------------------------
    FieldDefinition(
        "background.domains",
        "用户熟悉、从事或系统学习过的专业领域和知识领域，表示用户了解什么",
        "static",
    ),
    FieldDefinition(
        "background.skills",
        "用户明确掌握的技能名称列表，每项只写名称，如 C++、Python、SQL。熟练程度、使用场景和证据不写入名称",
        "static",
    ),

    # 8. 交互偏好
    FieldDefinition(
        "interaction.learning_style",
        "用户明确表达或反复表现出的学习偏好，例如先看示例再讲原理、边做边学。排除单次请求",
        "static",
    ),

    FieldDefinition(
        "interaction.preferences",
        "用户明确要求助手长期遵循的沟通与协作偏好列表，保留适用范围，如修改代码前先给方案并等确认。排除人格标签、单次要求和授权",
        "static",
    ),

    # ------------------------------------------------------------
    # 9. 长期目标
    # 使用结构化条目，不同时保存总字段和领域子字段。
    # ------------------------------------------------------------
    FieldDefinition(
        "goals.items",
        "用户明确提出、希望长期实现的目标列表，排除一次性任务和对助手的支持请求",
        "static",
    ),

    # ============================================================
    # 二、长期兴趣
    # ============================================================

    FieldDefinition(
        "interests.items",
        "用户明确表达或反复表现出的长期兴趣列表，包括主题、活动和内容偏好。排除偶尔查询，单项增删保留其他兴趣",
        "dynamic",
        365,
    ),



    # ============================================================
    # 三、持续生效的个性化、隐私与行动边界
    # ============================================================

    FieldDefinition(
        "boundaries.retention_policies",
        "禁止保存的画像字段或父路径列表。新增限制用 append，明确解除用 remove",
        "boundary",
    ),
    FieldDefinition(
        "boundaries.inference_policies",
        "禁止推断的画像字段或父路径列表。新增限制用 append，明确解除用 remove",
        "boundary",
    ),
    FieldDefinition(
        "boundaries.proactive_policies",
        "用户对主动建议、提醒、推荐、跟踪或推进任务的要求，保留适用范围",
        "boundary",
    ),
    FieldDefinition(
        "boundaries.content_policies",
        "内容与隐私限制列表，涵盖位置、第三方、敏感话题及表达限制。禁止保存或推断的要求须分别写入对应政策",
        "boundary",
    ),
)


CURRENT_FIELD_BY_PATH = {field.path: field for field in FIELDS}

FIELD_BY_PATH = CURRENT_FIELD_BY_PATH
ALLOWED_PATHS = frozenset(CURRENT_FIELD_BY_PATH)
PROFILE_GROUPS = frozenset(path.split(".", 1)[0] for path in ALLOWED_PATHS)
STORED_PATHS = ALLOWED_PATHS


def schema_for_prompt() -> str:
    return "\n".join(
        f"- {field.path} [{field.lifecycle}]: {field.description}" for field in FIELDS
    )
