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
        "明示称呼",
        "static",
    ),
    FieldDefinition(
        "basic.age",
        "明示年龄、年龄段或出生年，排除假设和推算",
        "static",
    ),
    FieldDefinition(
        "basic.languages",
        "常用语言及熟练度、场景",
        "static",
    ),
    FieldDefinition(
        "basic.education",
        "明示学历、专业、学校类型或学习阶段",
        "static",
    ),

    # ------------------------------------------------------------
    # 2. 职业与学习状态
    # ------------------------------------------------------------
    FieldDefinition(
        "occupation.status",
        "当前职业或学业状态，可多项，注明时段",
        "static",
    ),
    FieldDefinition(
        "occupation.title",
        "明示职位或职业",
        "static",
    ),
    FieldDefinition(
        "occupation.organization",
        "仅任务必要且允许记录的明示单位",
        "static",
    ),

    # ------------------------------------------------------------
    # 3. 常用设备与软件
    # ------------------------------------------------------------
    FieldDefinition(
        "ecosystem.devices",
        "长期使用的计算设备",
        "static",
    ),
    FieldDefinition(
        "ecosystem.operating_systems",
        "常用系统及版本、对应设备",
        "static",
    ),
    FieldDefinition(
        "ecosystem.software",
        "长期使用的软件名列表",
        "static",
    ),

    # ------------------------------------------------------------
    # 4. 家人、朋友与宠物
    # 父路径 life.relations 仅作为命名空间，不单独存储。
    # ------------------------------------------------------------
    FieldDefinition(
        "life.relations.family",
        "明示亲属或伴侣及必要照护，勿推断婚姻",
        "static",
    ),
    FieldDefinition(
        "life.relations.friends",
        "明示长期朋友及照护，勿从同事等关系推断",
        "static",
    ),
    FieldDefinition(
        "life.relations.pets",
        "宠物字符串列表，每项写“名字：种类”，可附年龄和照护需求",
        "static",
    ),

    # ------------------------------------------------------------
    # 5. 居住环境
    # ------------------------------------------------------------
    FieldDefinition(
        "life.residence.country_region",
        "常住国家或地区，排除籍贯、国籍和旅行地",
        "static",
    ),
    FieldDefinition(
        "life.residence.city",
        "仅常住城市名，出差、暂住、区县、地址和坐标一律跳过",
        "static",
    ),

    # ------------------------------------------------------------
    # 6. 生活方式
    # ------------------------------------------------------------
    FieldDefinition(
        "life.lifestyle.diet",
        "稳定饮食、忌口或过敏，保护健康及宗教隐私",
        "static",
    ),
    FieldDefinition(
        "life.lifestyle.routines",
        "作息、运动等日常习惯列表，排除通勤、消费，不推断疾病",
        "static",
    ),

    # ------------------------------------------------------------
    # 7. 知识与技能
    # ------------------------------------------------------------
    FieldDefinition(
        "background.domains",
        "熟悉或系统学习的领域",
        "static",
    ),
    FieldDefinition(
        "background.skills",
        "明示掌握的技能名列表，仅名称",
        "static",
    ),

    # 8. 交互偏好
    FieldDefinition(
        "interaction.learning_style",
        "明示或反复表现的学习偏好",
        "static",
    ),

    FieldDefinition(
        "interaction.preferences",
        "明示长期协作要求列表，含适用范围，排除单次要求、人格和授权",
        "static",
    ),

    # ------------------------------------------------------------
    # 9. 长期目标
    # 使用结构化条目，不同时保存总字段和领域子字段。
    # ------------------------------------------------------------
    FieldDefinition(
        "goals.items",
        "明示长期目标列表，排除临时任务和求助",
        "static",
    ),

    # ============================================================
    # 二、长期兴趣
    # ============================================================

    FieldDefinition(
        "interests.items",
        "明示或反复表现的长期兴趣列表，排除偶尔查询",
        "dynamic",
        365,
    ),



    # ============================================================
    # 三、持续生效的个性化、隐私与行动边界
    # ============================================================

    FieldDefinition(
        "boundaries.retention_policies",
        "禁存字段路径数组，新增 append，解除 remove",
        "boundary",
    ),
    FieldDefinition(
        "boundaries.inference_policies",
        "禁推断字段路径数组，新增 append，解除 remove",
        "boundary",
    ),
    FieldDefinition(
        "boundaries.proactive_policies",
        "主动建议、提醒及跟进要求和范围",
        "boundary",
    ),
    FieldDefinition(
        "boundaries.content_policies",
        "内容表达限制列表，不含禁存、禁推断",
        "boundary",
    ),
)


CURRENT_FIELD_BY_PATH = {field.path: field for field in FIELDS}

FIELD_BY_PATH = CURRENT_FIELD_BY_PATH
ALLOWED_PATHS = frozenset(CURRENT_FIELD_BY_PATH)
PROFILE_GROUPS = frozenset(path.split(".", 1)[0] for path in ALLOWED_PATHS)
STORED_PATHS = ALLOWED_PATHS
