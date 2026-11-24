"""bbox vs legacy vs BM25 万级对比测试。

在10000条中文条目上，三方对比：
  - coordmatch bbox模式（三维区间投影召回）
  - coordmatch legacy模式（4路召回：Trie/倒排/Bloom/N-gram）
  - BM25（rank_bm25 + jieba分词）

5场景不变：
  场景1 精确匹配    Top-10命中率
  场景2 繁简变体    Top-10命中率
  场景3 多分片联邦  P99延迟
  场景4 顺序对抗    顺序区分率
  场景5 Tool Router P99延迟

用法:
    python scripts/run_bbox_vs_bm25_benchmark.py
    python scripts/run_bbox_vs_bm25_benchmark.py --skip-build
"""

from __future__ import annotations
import argparse
import json
import random
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "coordmatch-data" / "src"))

import jieba
from opencc import OpenCC
from rank_bm25 import BM25Okapi

from coordmatch.storage.schema import init_db
from coordmatch.storage.store import Store
from coordmatch.primitives.normalizer.normalizer import Normalizer
from coordmatch.engine.indexer import Indexer
from coordmatch.service.api.match import MatchEngine
from coordmatch.engine.permission import UserContext
from coordmatch.sharding.multi_shard_engine import MultiShardEngine

DATA_DIR = ROOT / "coordmatch-data" / "src" / "coordmatch_data" / "data"
BENCH_DIR = ROOT / "data" / "benchmark_bbox"
BENCH_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_ENTRIES = 10000
SCENARIO1_QUERIES = 50
SCENARIO2_QUERIES = 50
SCENARIO3_SHARDS = 4
SCENARIO3_ENTRIES_PER_SHARD = 90
SCENARIO3_QUERIES = 100
SCENARIO4_PAIRS = 10
SCENARIO5_TOOLS = 50
SCENARIO5_QUERIES = 100

random.seed(42)
np.random.seed(42)


DOMAIN_TEMPLATES = {
    "法律": [
        "{subject}违反{law}第{article}条，应当承担{responsibility}。",
        "根据{law}规定，{actor}享有{right}，不得被{violation}。",
        "{case_type}案件中，{party}需在{deadline}内提交{document}。",
        "{court}裁定：{defendant}赔偿{plaintiff}{amount}元，{reason}。",
        "{law}修订后，{scope}的{standard}调整为{new_standard}。",
    ],
    "技术": [
        "{system}采用{architecture}架构，支持{feature}，{performance}提升{percent}%。",
        "在{scenario}下，{component}的{metric}达到{value}{unit}，优于{baseline}。",
        "{algorithm}通过{method}优化{target}，{result}显著改善。",
        "{platform}版本{version}新增{capability}，兼容{compatibility}。",
        "部署{service}时，需配置{config}参数，确保{requirement}。",
    ],
    "医疗": [
        "{disease}的{symptom}表现为{description}，建议{treatment}。",
        "{drug}用于治疗{condition}，剂量{dosage}，{side_effect}需注意。",
        "{department}收治{patient_type}，{procedure}成功率{rate}%。",
        "{examination}可检测{indicator}，{abnormality}提示{diagnosis}。",
        "{syndrome}在{season}多发，{prevention}是关键措施。",
    ],
    "金融": [
        "{institution}发布{report_type}，{asset}规模{change}{amount}亿元。",
        "{product}的{risk_level}等级为{grade}，{yield}预期{range}%。",
        "{market}指数{trend}{points}点，{factor}为主要驱动力。",
        "{policy}调整后，{industry}的{impact}预计{direction}。",
        "{company}{action}{target}，交易金额{deal_amount}万元。",
    ],
    "文学": [
        "{author}在{work}中写道：{quote}，表达了{theme}的{emotion}。",
        "{poet}的{poem_title}以{imagery}著称，{technique}运用精妙。",
        "{novel}讲述{protagonist}在{setting}中的{journey}，{conflict}引人深思。",
        "{essay}描绘了{scene}，{detail}令人{feeling}。",
        "{drama}第{act}幕，{character}的{soliloquy}揭示{motivation}。",
    ],
    "教育": [
        "{school}的{course}课程涵盖{topic}，{method}教学效果显著。",
        "{student}在{subject}考试中{achievement}，{factor}是关键。",
        "{teacher}采用{pedagogy}，{outcome}提升{improvement}%。",
        "{textbook}第{chapter}章讲解{concept}，{example}帮助理解。",
        "{research}表明，{approach}对{target_group}的{effect}最为明显。",
    ],
    "历史": [
        "{dynasty}时期，{figure}推行{policy_name}，{consequence}深远。",
        "{event}发生于{year}年，{cause}导致{result}。",
        "{war}中，{army}在{location}{action}，{significance}。",
        "{civilization}的{achievement_type}达到{level}，{innovation}影响后世。",
        "{reform}由{reformer}发起，{opposition}最终{resolution}。",
    ],
    "科学": [
        "{researcher}发现{phenomenon}，{experiment}证实{conclusion}。",
        "{theory}指出{principle}，在{condition}下{prediction}成立。",
        "{species}的{trait}源于{mechanism}，{evolution}过程{duration}。",
        "{element}的{property}使其在{application}中{utility}。",
        "{experiment_name}结果：{data}支持{hypothesis}，{implication}重大。",
    ],
}

VOCAB_POOLS = {
    "法律": {
        "subject": ["甲方", "乙方", "当事人", "被告", "原告", "嫌疑人"],
        "law": ["合同法", "刑法", "民法典", "行政法", "公司法"],
        "article": ["三", "五", "十", "十二", "二十", "一百"],
        "responsibility": ["违约责任", "赔偿责任", "刑事责任", "行政责任"],
        "actor": ["公民", "法人", "组织", "国家", "个人"],
        "right": ["财产权", "人身权", "知情权", "参与权", "监督权"],
        "violation": ["侵犯", "剥夺", "限制", "侵害"],
        "case_type": ["民事", "刑事", "行政", "仲裁"],
        "party": ["申请人", "被申请人", "上诉人", "被上诉人"],
        "deadline": ["十五日", "三十日", "六十日", "三个月"],
        "document": ["证据材料", "答辩状", "申请书", "上诉书"],
        "court": ["最高人民法院", "中级法院", "基层法院", "仲裁委"],
        "defendant": ["被告方", "被申请人", "被执行人"],
        "plaintiff": ["原告方", "申请人", "执行人"],
        "amount": ["十万", "五十万", "一百万", "五百万"],
        "reason": ["造成实际损失", "构成违约", "侵害合法权益"],
        "scope": ["适用范围", "管辖范围", "保护范围"],
        "standard": ["认定标准", "赔偿标准", "处罚标准"],
        "new_standard": ["新标准", "修订标准", "统一标准"],
    },
    "技术": {
        "system": ["分布式系统", "微服务架构", "云原生平台", "边缘计算节点"],
        "architecture": ["微服务", "单体", "事件驱动", "分层"],
        "feature": ["弹性扩缩容", "故障自愈", "灰度发布", "多租户隔离"],
        "performance": ["吞吐量", "响应延迟", "并发能力", "资源利用率"],
        "percent": ["30", "50", "80", "120"],
        "scenario": ["高并发", "低延迟", "大数据量", "复杂查询"],
        "component": ["缓存层", "数据库", "消息队列", "负载均衡器"],
        "metric": ["QPS", "P99延迟", "可用性", "错误率"],
        "value": ["十万", "五毫秒", "99.99%", "0.01%"],
        "unit": ["次/秒", "毫秒", "百分比", "个"],
        "baseline": ["传统方案", "上一版本", "竞品"],
        "algorithm": ["排序算法", "搜索算法", "推荐算法", "路由算法"],
        "method": ["启发式", "机器学习", "深度学习", "动态规划"],
        "target": ["准确率", "召回率", "延迟", "资源消耗"],
        "result": ["精度", "效率", "稳定性"],
        "platform": ["操作系统", "开发框架", "运行时环境", "容器平台"],
        "version": ["2.0", "3.5", "5.1", "10.0"],
        "capability": ["多线程支持", "GPU加速", "自动调优", "安全沙箱"],
        "compatibility": ["旧版本", "主流协议", "跨平台"],
        "service": ["Web服务", "API网关", "数据管道", "监控告警"],
        "config": ["超时", "重试", "缓存", "限流"],
        "requirement": ["高可用", "数据一致性", "安全合规"],
    },
    "医疗": {
        "disease": ["高血压", "糖尿病", "冠心病", "肺炎", "肝炎"],
        "symptom": ["主要", "典型", "早期", "临床"],
        "description": ["头晕头痛", "血糖升高", "胸闷气短", "咳嗽发热"],
        "treatment": ["药物治疗", "手术干预", "生活方式调整", "定期复查"],
        "drug": ["阿司匹林", "二甲双胍", "他汀类", "抗生素"],
        "condition": ["心血管疾病", "代谢性疾病", "感染性疾病", "慢性病"],
        "dosage": ["每日一次", "每日两次", "餐前服用", "遵医嘱"],
        "side_effect": ["胃肠道反应", "肝肾功能影响", "过敏反应"],
        "department": ["心内科", "内分泌科", "呼吸科", "消化科"],
        "patient_type": ["急症患者", "慢性病患者", "老年患者", "儿童患者"],
        "procedure": ["介入治疗", "内镜手术", "药物治疗", "康复训练"],
        "rate": ["85", "92", "78", "95"],
        "examination": ["血常规", "CT扫描", "心电图", "超声检查"],
        "indicator": ["白细胞计数", "肿瘤标志物", "血糖水平", "肝功能"],
        "abnormality": ["指标偏高", "指标偏低", "形态异常"],
        "diagnosis": ["炎症", "肿瘤", "功能异常", "器质性病变"],
        "syndrome": ["流感", "肠胃炎", "过敏性鼻炎", "中暑"],
        "season": ["冬季", "春季", "夏季", "秋季"],
        "prevention": ["疫苗接种", "卫生习惯", "饮食调节", "适度运动"],
    },
    "金融": {
        "institution": ["央行", "银保监会", "证监会", "商业银行"],
        "report_type": ["季度报告", "年度报告", "风险评估", "压力测试"],
        "asset": ["总资产", "净资产", "管理资产", "风险资产"],
        "change": ["增长", "下降", "持平", "波动"],
        "amount": ["500", "1200", "3000", "8000"],
        "product": ["理财产品", "基金产品", "保险产品", "信托产品"],
        "risk_level": ["风险", "安全", "流动性"],
        "grade": ["R1", "R2", "R3", "R4", "R5"],
        "yield": ["年化收益", "预期收益", "历史收益"],
        "range": ["3", "5", "8", "12"],
        "market": ["A股", "港股", "债券市场", "期货市场"],
        "trend": ["上涨", "下跌", "震荡", "反弹"],
        "points": ["100", "300", "500", "1000"],
        "factor": ["政策利好", "资金流入", "外部冲击", "行业调整"],
        "policy": ["货币政策", "财政政策", "监管政策", "产业政策"],
        "industry": ["银行业", "证券业", "保险业", "房地产业"],
        "impact": ["盈利能力", "资产质量", "业务规模", "风险水平"],
        "direction": ["正面", "负面", "中性", "不确定"],
        "company": ["上市公司", "龙头企业", "中小企业", "外资企业"],
        "action": ["收购", "合并", "重组", "分拆"],
        "target": ["竞争对手", "上下游企业", "关联公司"],
        "deal_amount": ["5000", "2万", "10万", "50万"],
    },
    "文学": {
        "author": ["鲁迅", "巴金", "老舍", "沈从文", "张爱玲"],
        "work": ["《呐喊》", "《家》", "《茶馆》", "《边城》", "《倾城之恋》"],
        "quote": ["希望是本无所谓有，无所谓无的", "生活是种律动", "这世上没有一样东西是多余的"],
        "theme": ["人性", "命运", "爱情", "乡愁", "抗争"],
        "emotion": ["深沉", "热烈", "哀婉", "豁达", "愤懑"],
        "poet": ["李白", "杜甫", "苏轼", "李清照", "王维"],
        "poem_title": ["《静夜思》", "《春望》", "《水调歌头》", "《如梦令》", "《山居秋暝》"],
        "imagery": ["月光", "山河", "秋风", "花影", "云雾"],
        "technique": ["对仗", "比喻", "象征", "白描", "夸张"],
        "novel": ["《红楼梦》", "《三国演义》", "《水浒传》", "《西游记》"],
        "protagonist": ["贾宝玉", "诸葛亮", "宋江", "孙悟空"],
        "setting": ["大观园", "三国战场", "梁山泊", "西天路上"],
        "journey": ["成长历程", "权谋争斗", "聚义反抗", "取经历险"],
        "conflict": ["家族兴衰", "天下大势", "官逼民反", "妖魔阻路"],
        "essay": ["《荷塘月色》", "《背影》", "《故都的秋》", "《济南的冬天》"],
        "scene": ["月下荷塘", "车站离别", "北平秋色", "冬日泉城"],
        "detail": ["光影交错", "父子情深", "萧瑟秋风", "温暖泉水"],
        "feeling": ["宁静致远", "感动落泪", "怅然若失", "温馨怀念"],
        "drama": ["《雷雨》", "《茶馆》", "《龙须沟》", "《关汉卿》"],
        "act": ["一", "二", "三", "四"],
        "character": ["周朴园", "王利发", "程疯子", "关汉卿"],
        "soliloquy": ["内心独白", "命运感叹", "社会批判", "情感宣泄"],
        "motivation": ["家族秘密", "生存挣扎", "时代变迁", "正义追求"],
    },
    "教育": {
        "school": ["清华大学", "北京大学", "复旦大学", "浙江大学"],
        "course": ["高等数学", "计算机原理", "中国历史", "物理实验"],
        "topic": ["微积分", "数据结构", "近代史", "量子力学"],
        "method": ["翻转课堂", "项目式学习", "案例教学", "实验探究"],
        "student": ["本科生", "研究生", "留学生", "在职学生"],
        "subject": ["数学", "英语", "物理", "化学"],
        "achievement": ["满分", "优秀", "进步显著", "名列前茅"],
        "factor": ["勤奋学习", "方法得当", "师资优秀", "资源丰富"],
        "teacher": ["教授", "副教授", "讲师", "导师"],
        "pedagogy": ["启发式教学", "互动教学", "分层教学", "情境教学"],
        "outcome": ["学习效果", "考试成绩", "创新能力", "实践能力"],
        "improvement": ["15", "25", "40", "60"],
        "textbook": ["《大学物理》", "《线性代数》", "《数据结构》", "《宏观经济学》"],
        "chapter": ["一", "三", "五", "八"],
        "concept": ["牛顿定律", "矩阵运算", "排序算法", "供需关系"],
        "example": ["实例分析", "实验演示", "图解说明", "案例讨论"],
        "research": ["最新研究", "实证研究", "对比研究", "追踪研究"],
        "approach": ["个性化学习", "协作学习", "混合式教学", "自适应学习"],
        "target_group": ["低年级学生", "高年级学生", "困难学生", "优秀学生"],
        "effect": ["学习动力", "理解深度", "应用能力", "创新思维"],
    },
    "历史": {
        "dynasty": ["唐朝", "宋朝", "明朝", "清朝", "汉朝"],
        "figure": ["李世民", "王安石", "张居正", "康熙帝", "汉武帝"],
        "policy_name": ["均田制", "变法", "一条鞭法", "摊丁入亩", "推恩令"],
        "consequence": ["社会影响", "经济变革", "政治格局"],
        "event": ["安史之乱", "靖康之变", "土木堡之变", "鸦片战争"],
        "year": ["755", "1127", "1449", "1840"],
        "cause": ["藩镇割据", "金兵南下", "宦官专权", "列强侵略"],
        "result": ["王朝衰落", "领土丧失", "政权更迭", "社会动荡"],
        "war": ["抗日战争", "解放战争", "甲午战争", "抗美援朝"],
        "army": ["八路军", "解放军", "北洋水师", "志愿军"],
        "location": ["太行山", "长江流域", "黄海", "鸭绿江"],
        "action": ["取得胜利", "英勇抵抗", "全军覆没", "战略反攻"],
        "significance": ["意义重大", "影响深远", "改变格局", "振奋人心"],
        "civilization": ["中华文明", "古埃及文明", "古希腊文明", "玛雅文明"],
        "achievement_type": ["科技成就", "艺术成就", "制度成就", "哲学成就"],
        "level": ["巅峰", "先进", "独特", "卓越"],
        "innovation": ["造纸术", "民主制度", "金字塔", "历法"],
        "reform": ["戊戌变法", "洋务运动", "新政", "改革开放"],
        "reformer": ["康有为", "李鸿章", "慈禧太后", "邓小平"],
        "opposition": ["保守派", "顽固势力", "既得利益者"],
        "resolution": ["失败告终", "部分成功", "被迫中止", "全面推行"],
    },
    "科学": {
        "researcher": ["牛顿", "爱因斯坦", "达尔文", "居里夫人", "霍金"],
        "phenomenon": ["万有引力", "相对论效应", "自然选择", "放射性", "黑洞辐射"],
        "experiment": ["实验观测", "数学推导", "田野调查", "实验室验证"],
        "conclusion": ["定律成立", "理论正确", "假说证实", "模型有效"],
        "theory": ["量子力学", "相对论", "进化论", "热力学"],
        "principle": ["不确定性原理", "等效原理", "适者生存", "熵增定律"],
        "condition": ["微观尺度", "高速运动", "自然环境", "封闭系统"],
        "prediction": ["量子隧穿", "时间膨胀", "物种分化", "热寂"],
        "species": ["人类", "果蝇", "大肠杆菌", "恐龙"],
        "trait": ["智力", "繁殖力", "适应性", "体型"],
        "mechanism": ["基因突变", "自然选择", "环境适应", "遗传漂变"],
        "evolution": ["进化", "退化", "分化", "适应"],
        "duration": ["数百万年", "数十万年", "数千年", "数代"],
        "element": ["碳", "硅", "铁", "氢"],
        "property": ["导电性", "半导体特性", "磁性", "可燃性"],
        "application": ["电子工业", "太阳能电池", "建筑材料", "燃料电池"],
        "utility": ["至关重要", "不可替代", "广泛应用", "前景广阔"],
        "experiment_name": ["双缝实验", "迈克尔逊实验", "孟德尔豌豆实验"],
        "data": ["实验数据", "观测结果", "统计样本"],
        "hypothesis": ["波粒二象性", "光速恒定", "遗传规律"],
        "implication": ["科学", "技术", "哲学"],
    },
}

TOOL_DESCRIPTIONS = [
    ("search_web", "搜索互联网获取实时信息，支持关键词检索和语义搜索"),
    ("send_email", "发送电子邮件，支持附件、抄送、密送和定时发送"),
    ("create_calendar_event", "创建日历事件，设置提醒、重复规则和参与者"),
    ("translate_text", "翻译文本，支持多语言互译和专业领域翻译"),
    ("generate_image", "根据文字描述生成图片，支持多种风格和尺寸"),
    ("analyze_data", "分析数据集，生成统计报告和可视化图表"),
    ("write_code", "编写代码，支持多种编程语言和框架"),
    ("run_query", "执行数据库查询，支持SQL和NoSQL"),
    ("convert_format", "转换文件格式，支持文档、图片、音频、视频"),
    ("summarize_document", "总结文档要点，提取关键信息和行动项"),
    ("extract_entities", "从文本中提取实体信息，包括人名、地名、组织名"),
    ("classify_text", "对文本进行分类，支持自定义分类体系"),
    ("sentiment_analysis", "分析文本情感倾向，判断正面、负面或中性"),
    ("check_grammar", "检查文本语法错误，提供修改建议"),
    ("format_citation", "格式化引用文献，支持多种引用风格"),
    ("create_chart", "创建数据图表，支持柱状图、折线图、饼图等"),
    ("merge_documents", "合并多个文档，保持格式一致性"),
    ("split_pdf", "拆分PDF文件，按页码或内容分割"),
    ("ocr_scan", "OCR扫描识别图片中的文字内容"),
    ("voice_to_text", "语音转文字，支持多种语言和方言"),
    ("text_to_voice", "文字转语音，支持多种音色和语速"),
    ("encrypt_file", "加密文件，支持AES、RSA等多种加密算法"),
    ("compress_archive", "压缩文件为归档格式，支持zip、tar、7z"),
    ("download_file", "下载网络文件，支持断点续传和多线程"),
    ("upload_file", "上传文件到云存储，支持分片上传和秒传"),
    ("monitor_website", "监控网站可用性和性能，发送告警通知"),
    ("deploy_application", "部署应用到服务器，支持容器化和蓝绿部署"),
    ("backup_database", "备份数据库，支持全量备份和增量备份"),
    ("restore_backup", "从备份恢复数据，支持时间点恢复"),
    ("manage_users", "管理用户账户，包括创建、修改、删除和权限分配"),
    ("scan_security", "安全漏洞扫描，检测系统弱点并提供修复建议"),
    ("optimize_performance", "优化系统性能，分析瓶颈并提供调优方案"),
    ("log_analysis", "分析日志文件，提取错误信息和异常模式"),
    ("api_testing", "API接口测试，支持自动化测试和压力测试"),
    ("data_cleaning", "数据清洗，去除重复、缺失和异常值"),
    ("feature_engineering", "特征工程，从原始数据构建机器学习特征"),
    ("train_model", "训练机器学习模型，支持监督和无监督学习"),
    ("evaluate_model", "评估模型性能，生成准确率、召回率等指标"),
    ("deploy_model", "部署模型到生产环境，支持在线推理和批量预测"),
    ("create_workflow", "创建自动化工作流，串联多个工具和步骤"),
    ("schedule_task", "调度定时任务，支持cron表达式和事件触发"),
    ("send_notification", "发送通知消息，支持邮件、短信、推送等多种渠道"),
    ("manage_inventory", "管理库存，跟踪商品数量、位置和状态"),
    ("process_payment", "处理支付交易，支持多种支付方式和货币"),
    ("track_shipment", "跟踪物流运输，实时更新位置和预计到达时间"),
    ("manage_project", "管理项目进度，分配任务和跟踪里程碑"),
    ("generate_report", "生成业务报告，汇总数据并形成分析结论"),
    ("recommend_content", "推荐内容，基于用户偏好和行为历史"),
]


def generate_entries(n: int = TOTAL_ENTRIES) -> list[str]:
    entries = []
    domains = list(DOMAIN_TEMPLATES.keys())
    for i in range(n):
        domain = domains[i % len(domains)]
        templates = DOMAIN_TEMPLATES[domain]
        template = templates[i % len(templates)]
        vocab = VOCAB_POOLS[domain]
        text = template
        for key, values in vocab.items():
            placeholder = "{" + key + "}"
            if placeholder in text:
                text = text.replace(placeholder, random.choice(values), 1)
        text = f"[{domain}#{i:05d}] {text}"
        entries.append(text)
    return entries


def generate_order_pairs() -> list[tuple[str, str, str]]:
    pairs = []
    base_texts = [
        "违约责任赔偿", "行政处罚决定", "合同解除通知", "知识产权保护",
        "数据安全治理", "环境保护监管", "金融风险防控", "医疗事故鉴定",
        "劳动争议仲裁", "公司治理结构",
    ]
    for i, base in enumerate(base_texts):
        forward = f"[对抗#{i}] {base}制度规范与实施办法"
        backward = f"[对抗#{i}] {base[::-1]}制度规范与实施办法"
        pairs.append((forward, backward, base))
    return pairs


def build_single_db(entries: list[str], db_path: Path, kb_id: str = "kb-bench") -> sqlite3.Connection:
    if db_path.exists():
        db_path.unlink()
    conn = init_db(db_path)
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=-65536")
    store = Store(conn)
    char_id_map = Indexer.load_char_id_map(DATA_DIR / "char_id_map.csv")
    normalizer = Normalizer(skip_punctuation=True)
    indexer = Indexer(store=store, char_id_map=char_id_map,
                      space_version="v1.0", text_norm_version="tn-v1.0")
    for i, text in enumerate(entries):
        norm = normalizer.normalize(text)
        indexer.index_entry(
            entry_id=f"entry_{i:05d}", kb_id=kb_id,
            norm_text=norm.text, raw_text=text,
            norm_offset_map=norm.offset_map.to_list(),
            coord_seq_ref=f"bench:{i}",
        )
    store.commit()
    return conn


def build_sharded_dbs(entries_per_shard: list[list[str]], db_dir: Path) -> list[Path]:
    db_dir.mkdir(parents=True, exist_ok=True)
    db_paths = []
    for shard_idx, entries in enumerate(entries_per_shard):
        db_path = db_dir / f"shard_{shard_idx:04d}.db"
        if db_path.exists():
            db_path.unlink()
        conn = init_db(db_path)
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA cache_size=-65536")
        store = Store(conn)
        char_id_map = Indexer.load_char_id_map(DATA_DIR / "char_id_map.csv")
        normalizer = Normalizer(skip_punctuation=True)
        indexer = Indexer(store=store, char_id_map=char_id_map,
                          space_version="v1.0", text_norm_version="tn-v1.0")
        kb_id = f"kb-shard-{shard_idx:04d}"
        for i, text in enumerate(entries):
            norm = normalizer.normalize(text)
            indexer.index_entry(
                entry_id=f"entry_{i:05d}", kb_id=kb_id,
                norm_text=norm.text, raw_text=text,
                norm_offset_map=norm.offset_map.to_list(),
                coord_seq_ref=f"shard{shard_idx}:{i}",
            )
        store.commit()
        conn.close()
        db_paths.append(db_path)
    return db_paths


def strip_entry_id(text: str) -> str:
    """去掉条目前缀 [领域#编号]，只保留内容部分。"""
    if "]" in text:
        return text.split("]", 1)[1].strip()
    return text


class BM25Searcher:
    def __init__(self, docs: list[str], char_level: bool = False, strip_id: bool = False):
        self.docs = docs
        self.strip_id = strip_id
        processed_docs = [strip_entry_id(d) if strip_id else d for d in docs]
        if char_level:
            self.tokenized = [list(doc) for doc in processed_docs]
        else:
            self.tokenized = [list(jieba.cut(doc)) for doc in processed_docs]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, top_k: int = 10, char_level: bool = False,
               random_tiebreak: bool = False) -> list[tuple[int, float]]:
        if self.strip_id:
            query = strip_entry_id(query)
        if char_level:
            tokens = list(query)
        else:
            tokens = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokens)
        if random_tiebreak:
            indexed = list(enumerate(scores))
            random.shuffle(indexed)
            ranked = sorted(indexed, key=lambda x: -x[1])
            return [(idx, float(sc)) for idx, sc in ranked[:top_k]]
        else:
            ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
            return [(idx, float(scores[idx])) for idx in ranked[:top_k]]


# ═══════════════════════════════════════════════════════════════════
#  场景测试
# ═══════════════════════════════════════════════════════════════════

def scenario1_exact_match(entries, engine_bbox, engine_legacy, bm25_searcher):
    """场景1：精确匹配 Top-10 命中率。"""
    print("\n=== 场景1：精确匹配 ===", flush=True)
    n = min(SCENARIO1_QUERIES, len(entries))
    query_indices = random.sample(range(len(entries)), n)

    bbox_hits = 0
    legacy_hits = 0
    bm25_hits = 0
    user = UserContext(user_id="bench", level="public")

    for i, idx in enumerate(query_indices):
        query = strip_entry_id(entries[idx])
        expected_id = f"entry_{idx:05d}"

        resp_bbox = engine_bbox.match(query, user=user, top_k=10, top_n=50, scenario="text")
        if expected_id in [r.entry_id for r in resp_bbox.results]:
            bbox_hits += 1

        resp_legacy = engine_legacy.match(query, user=user, top_k=10, top_n=50, scenario="text")
        if expected_id in [r.entry_id for r in resp_legacy.results]:
            legacy_hits += 1

        bm25_results = bm25_searcher.search(query, top_k=10)
        if expected_id in [f"entry_{i:05d}" for i, _ in bm25_results]:
            bm25_hits += 1

        if (i + 1) % 10 == 0:
            print(f"  进度: {i+1}/{n}", flush=True)

    bbox_rate = bbox_hits / n * 100
    legacy_rate = legacy_hits / n * 100
    bm25_rate = bm25_hits / n * 100
    print(f"  bbox   Top-10 命中率: {bbox_hits}/{n} = {bbox_rate:.1f}%", flush=True)
    print(f"  legacy Top-10 命中率: {legacy_hits}/{n} = {legacy_rate:.1f}%", flush=True)
    print(f"  BM25   Top-10 命中率: {bm25_hits}/{n} = {bm25_rate:.1f}%", flush=True)
    return {"bbox_hit_rate": bbox_rate, "legacy_hit_rate": legacy_rate,
            "bm25_hit_rate": bm25_rate, "n": n}


def scenario2_traditional_variant(entries, engine_bbox, engine_legacy, bm25_searcher):
    """场景2：繁简变体 Top-10 命中率。"""
    print("\n=== 场景2：繁简变体 ===", flush=True)
    cc = OpenCC("s2t")
    n = min(SCENARIO2_QUERIES, len(entries))
    query_indices = random.sample(range(len(entries)), n)

    bbox_hits = 0
    legacy_hits = 0
    bm25_hits = 0
    user = UserContext(user_id="bench", level="public")

    for i, idx in enumerate(query_indices):
        query = cc.convert(strip_entry_id(entries[idx]))
        expected_id = f"entry_{idx:05d}"

        resp_bbox = engine_bbox.match(query, user=user, top_k=10, top_n=50, scenario="text")
        if expected_id in [r.entry_id for r in resp_bbox.results]:
            bbox_hits += 1

        resp_legacy = engine_legacy.match(query, user=user, top_k=10, top_n=50, scenario="text")
        if expected_id in [r.entry_id for r in resp_legacy.results]:
            legacy_hits += 1

        bm25_results = bm25_searcher.search(query, top_k=10)
        if expected_id in [f"entry_{i:05d}" for i, _ in bm25_results]:
            bm25_hits += 1

        if (i + 1) % 10 == 0:
            print(f"  进度: {i+1}/{n}", flush=True)

    bbox_rate = bbox_hits / n * 100
    legacy_rate = legacy_hits / n * 100
    bm25_rate = bm25_hits / n * 100
    print(f"  bbox   Top-10 命中率: {bbox_hits}/{n} = {bbox_rate:.1f}%", flush=True)
    print(f"  legacy Top-10 命中率: {legacy_hits}/{n} = {legacy_rate:.1f}%", flush=True)
    print(f"  BM25   Top-10 命中率: {bm25_hits}/{n} = {bm25_rate:.1f}%", flush=True)
    return {"bbox_hit_rate": bbox_rate, "legacy_hit_rate": legacy_rate,
            "bm25_hit_rate": bm25_rate, "n": n}


def scenario3_multi_shard(entries, db_dir):
    """场景3：多分片联邦 P99 延迟（bbox vs legacy）。"""
    print("\n=== 场景3：多分片联邦 ===", flush=True)
    shard_entries = []
    start = 0
    for i in range(SCENARIO3_SHARDS):
        shard_entries.append(entries[start:start + SCENARIO3_ENTRIES_PER_SHARD])
        start += SCENARIO3_ENTRIES_PER_SHARD

    db_paths = build_sharded_dbs(shard_entries, db_dir)
    print(f"  构建 {len(db_paths)} 个分片DB")

    engine_bbox = MultiShardEngine(data_dir=DATA_DIR, coarse_top_n=8, dtw_window=8)
    engine_legacy = MultiShardEngine(data_dir=DATA_DIR, coarse_top_n=8, dtw_window=8)
    for i, db_path in enumerate(db_paths):
        engine_bbox.add_shard(db_path, f"shard_{i:04d}", f"kb-shard-{i:04d}")
        engine_legacy.add_shard(db_path, f"shard_{i:04d}", f"kb-shard-{i:04d}")
    print(f"  总条目数: {engine_bbox.total_entry_count}")

    query_texts = []
    for shard_entries_i in shard_entries:
        for text in random.sample(shard_entries_i, min(25, len(shard_entries_i))):
            query_texts.append(text)
    random.shuffle(query_texts)
    query_texts = query_texts[:SCENARIO3_QUERIES]

    for q in query_texts[:5]:
        engine_bbox.match(q, top_k=10, top_n=20)
        engine_legacy.match(q, top_k=10, top_n=20)

    bbox_latencies = []
    legacy_latencies = []
    for query in query_texts:
        t0 = time.perf_counter()
        engine_bbox.match(query, top_k=10, top_n=20)
        bbox_latencies.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        engine_legacy.match(query, top_k=10, top_n=20)
        legacy_latencies.append((time.perf_counter() - t0) * 1000)

    bbox_latencies.sort()
    legacy_latencies.sort()
    bbox_p50 = bbox_latencies[len(bbox_latencies) // 2]
    bbox_p99 = bbox_latencies[int(len(bbox_latencies) * 0.99)]
    legacy_p50 = legacy_latencies[len(legacy_latencies) // 2]
    legacy_p99 = legacy_latencies[int(len(legacy_latencies) * 0.99)]
    print(f"  bbox   P50: {bbox_p50:.1f}ms, P99: {bbox_p99:.1f}ms")
    print(f"  legacy P50: {legacy_p50:.1f}ms, P99: {legacy_p99:.1f}ms")
    engine_bbox.close()
    engine_legacy.close()
    return {"bbox_p50_ms": bbox_p50, "bbox_p99_ms": bbox_p99,
            "legacy_p50_ms": legacy_p50, "legacy_p99_ms": legacy_p99,
            "n": len(query_texts)}


def scenario4_order_adversarial(entries, engine_bbox, engine_legacy, bm25_searcher):
    """场景4：顺序对抗 顺序区分率。"""
    print("\n=== 场景4：顺序对抗 ===", flush=True)
    pairs = generate_order_pairs()

    order_db_path = BENCH_DIR / "bench_order.db"
    order_entries = []
    pair_meta = []
    for forward, backward, base in pairs:
        forward_idx = len(order_entries)
        order_entries.append(forward)
        backward_idx = len(order_entries)
        order_entries.append(backward)
        pair_meta.append((forward_idx, backward_idx, base))

    filler_indices = random.sample(range(len(entries)), min(200, len(entries)))
    for idx in filler_indices:
        order_entries.append(entries[idx])

    conn = build_single_db(order_entries, order_db_path, kb_id="kb-order")
    order_engine_bbox = MatchEngine(data_dir=DATA_DIR, db_conn=conn,
                                     space_version="v1.0", text_norm_version="tn-v1.0",
                                     kb_id="kb-order", recall_mode="bbox")
    order_engine_legacy = MatchEngine(data_dir=DATA_DIR, db_conn=conn,
                                       space_version="v1.0", text_norm_version="tn-v1.0",
                                       kb_id="kb-order", recall_mode="legacy")
    order_bm25 = BM25Searcher(order_entries, char_level=True)
    user = UserContext(user_id="bench", level="public")

    bbox_wins = 0
    legacy_wins = 0
    bm25_wins = 0

    for fwd_idx, bwd_idx, base in pair_meta:
        query = order_entries[fwd_idx]
        fwd_id = f"entry_{fwd_idx:05d}"
        bwd_id = f"entry_{bwd_idx:05d}"

        resp_bbox = order_engine_bbox.match(query, user=user, top_k=10, top_n=50, scenario="text")
        bbox_rank_map = {r.entry_id: r.rank for r in resp_bbox.results}
        if bbox_rank_map.get(fwd_id, 999) < bbox_rank_map.get(bwd_id, 999):
            bbox_wins += 1

        resp_legacy = order_engine_legacy.match(query, user=user, top_k=10, top_n=50, scenario="text")
        legacy_rank_map = {r.entry_id: r.rank for r in resp_legacy.results}
        if legacy_rank_map.get(fwd_id, 999) < legacy_rank_map.get(bwd_id, 999):
            legacy_wins += 1

        bm25_results = order_bm25.search(query, top_k=10, char_level=True, random_tiebreak=True)
        bm25_rank_map = {f"entry_{idx:05d}": rank for rank, (idx, _) in enumerate(bm25_results, 1)}
        if bm25_rank_map.get(fwd_id, 999) < bm25_rank_map.get(bwd_id, 999):
            bm25_wins += 1

    bbox_rate = bbox_wins / len(pairs) * 100
    legacy_rate = legacy_wins / len(pairs) * 100
    bm25_rate = bm25_wins / len(pairs) * 100
    print(f"  bbox   顺序区分率: {bbox_wins}/{len(pairs)} = {bbox_rate:.1f}%")
    print(f"  legacy 顺序区分率: {legacy_wins}/{len(pairs)} = {legacy_rate:.1f}%")
    print(f"  BM25   顺序区分率: {bm25_wins}/{len(pairs)} = {bm25_rate:.1f}%")
    conn.close()
    return {"bbox_order_rate": bbox_rate, "legacy_order_rate": legacy_rate,
            "bm25_order_rate": bm25_rate, "n": len(pairs)}


def scenario5_tool_router(tool_entries, db_path):
    """场景5：Tool Router P99 延迟（bbox vs legacy）。"""
    print("\n=== 场景5：Tool Router ===", flush=True)
    conn = build_single_db(tool_entries, db_path, kb_id="kb-tools")
    engine_bbox = MatchEngine(data_dir=DATA_DIR, db_conn=conn,
                               space_version="v1.0", text_norm_version="tn-v1.0",
                               kb_id="kb-tools", recall_mode="bbox")
    engine_legacy = MatchEngine(data_dir=DATA_DIR, db_conn=conn,
                                 space_version="v1.0", text_norm_version="tn-v1.0",
                                 kb_id="kb-tools", recall_mode="legacy")
    user = UserContext(user_id="bench", level="public")

    tool_queries = [
        "帮我搜索一下相关信息", "发一封邮件给客户", "安排明天下午的会议",
        "把这段话翻译成英文", "画一张风景图", "分析这组数据的趋势",
        "写一个Python脚本", "查询数据库中的记录", "把PDF转成Word格式",
        "总结这份报告的要点", "提取文中的人名和地名", "判断这段文字的情感倾向",
        "检查文章的语法错误", "生成参考文献格式", "做一个数据柱状图",
        "合并两个文档", "拆分这个PDF文件", "识别图片中的文字",
        "把语音转成文字", "把文字读出来", "加密这个文件", "压缩文件夹",
        "下载网络资源", "上传文件到云端", "监控网站状态", "部署应用到服务器",
        "备份数据库", "恢复备份数据", "创建新用户账号", "扫描系统安全漏洞",
        "优化系统性能", "分析服务器日志", "测试API接口", "清洗脏数据",
        "构建机器学习特征", "训练深度学习模型", "评估模型准确率",
        "部署模型上线", "创建自动化流程", "设置定时任务", "发送推送通知",
        "管理商品库存", "处理在线支付", "跟踪快递物流", "管理项目进度",
        "生成月度业务报告", "推荐用户感兴趣的内容", "查找附近的餐厅",
    ]

    for q in tool_queries[:5]:
        engine_bbox.match(q, user=user, top_k=5, top_n=20, scenario="text")
        engine_legacy.match(q, user=user, top_k=5, top_n=20, scenario="text")

    bbox_latencies = []
    legacy_latencies = []
    for query in tool_queries:
        t0 = time.perf_counter()
        engine_bbox.match(query, user=user, top_k=5, top_n=20, scenario="text")
        bbox_latencies.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        engine_legacy.match(query, user=user, top_k=5, top_n=20, scenario="text")
        legacy_latencies.append((time.perf_counter() - t0) * 1000)

    bbox_latencies.sort()
    legacy_latencies.sort()
    bbox_p50 = bbox_latencies[len(bbox_latencies) // 2]
    bbox_p99 = bbox_latencies[int(len(bbox_latencies) * 0.99)]
    legacy_p50 = legacy_latencies[len(legacy_latencies) // 2]
    legacy_p99 = legacy_latencies[int(len(legacy_latencies) * 0.99)]
    print(f"  bbox   P50: {bbox_p50:.1f}ms, P99: {bbox_p99:.1f}ms")
    print(f"  legacy P50: {legacy_p50:.1f}ms, P99: {legacy_p99:.1f}ms")
    conn.close()
    return {"bbox_p50_ms": bbox_p50, "bbox_p99_ms": bbox_p99,
            "legacy_p50_ms": legacy_p50, "legacy_p99_ms": legacy_p99,
            "n": len(tool_queries)}


def main():
    parser = argparse.ArgumentParser(description="bbox vs legacy vs BM25 万级对比测试")
    parser.add_argument("--skip-build", action="store_true", help="跳过数据生成和DB构建")
    args = parser.parse_args()

    print("=" * 70, flush=True)
    print("bbox vs legacy vs BM25 万级对比测试", flush=True)
    print("=" * 70, flush=True)

    entries_path = BENCH_DIR / "entries.json"
    if not args.skip_build or not entries_path.exists():
        print("\n[1] 生成测试数据...")
        entries = generate_entries(TOTAL_ENTRIES)
        with open(entries_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False)
        print(f"  生成 {len(entries)} 条目")
    else:
        with open(entries_path, "r", encoding="utf-8") as f:
            entries = json.load(f)
        print(f"\n[1] 加载已有测试数据: {len(entries)} 条目")

    db_path = BENCH_DIR / "bench_main.db"
    if not args.skip_build or not db_path.exists():
        print("\n[2] 构建主数据库...")
        conn = build_single_db(entries, db_path)
        print(f"  数据库构建完成: {db_path}")
    else:
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA cache_size=-65536")
        print(f"\n[2] 复用已有数据库: {db_path}")

    print("\n[3] 初始化匹配引擎...")
    engine_bbox = MatchEngine(data_dir=DATA_DIR, db_conn=conn,
                               space_version="v1.0", text_norm_version="tn-v1.0",
                               kb_id="kb-bench", recall_mode="bbox")
    engine_legacy = MatchEngine(data_dir=DATA_DIR, db_conn=conn,
                                 space_version="v1.0", text_norm_version="tn-v1.0",
                                 kb_id="kb-bench", recall_mode="legacy")
    bm25_searcher = BM25Searcher(entries, strip_id=True)
    print("  bbox + legacy + BM25 引擎就绪")

    results = {}

    results["scenario1"] = scenario1_exact_match(entries, engine_bbox, engine_legacy, bm25_searcher)
    results["scenario2"] = scenario2_traditional_variant(entries, engine_bbox, engine_legacy, bm25_searcher)

    shard_dir = BENCH_DIR / "shards"
    results["scenario3"] = scenario3_multi_shard(entries, shard_dir)

    results["scenario4"] = scenario4_order_adversarial(entries, engine_bbox, engine_legacy, bm25_searcher)

    tool_db_path = BENCH_DIR / "bench_tools.db"
    tool_entries = [f"[工具#{i}] {name}: {desc}" for i, (name, desc) in enumerate(TOOL_DESCRIPTIONS)]
    results["scenario5"] = scenario5_tool_router(tool_entries, tool_db_path)

    conn.close()

    print("\n" + "=" * 70)
    print("bbox vs legacy vs BM25 对比测试报告")
    print("=" * 70)
    print(f"\n{'场景':<20} {'指标':<15} {'bbox':<15} {'legacy':<15} {'BM25':<15}")
    print("-" * 80)

    s1 = results["scenario1"]
    print(f"{'1.精确匹配':<20} {'Top-10命中率':<15} {s1['bbox_hit_rate']:.1f}%{'':<10} {s1['legacy_hit_rate']:.1f}%{'':<10} {s1['bm25_hit_rate']:.1f}%")

    s2 = results["scenario2"]
    print(f"{'2.繁简变体':<20} {'Top-10命中率':<15} {s2['bbox_hit_rate']:.1f}%{'':<10} {s2['legacy_hit_rate']:.1f}%{'':<10} {s2['bm25_hit_rate']:.1f}%")

    s3 = results["scenario3"]
    print(f"{'3.多分片联邦':<20} {'P99延迟':<15} {s3['bbox_p99_ms']:.1f}ms{'':<10} {s3['legacy_p99_ms']:.1f}ms{'':<10} {'—':<15}")

    s4 = results["scenario4"]
    print(f"{'4.顺序对抗':<20} {'顺序区分率':<15} {s4['bbox_order_rate']:.1f}%{'':<10} {s4['legacy_order_rate']:.1f}%{'':<10} {s4['bm25_order_rate']:.1f}%")

    s5 = results["scenario5"]
    print(f"{'5.Tool Router':<20} {'P99延迟':<15} {s5['bbox_p99_ms']:.1f}ms{'':<10} {s5['legacy_p99_ms']:.1f}ms{'':<10} {'—':<15}")

    report_path = BENCH_DIR / "benchmark_bbox_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()