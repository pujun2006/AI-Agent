import random
import logging
from typing import List, Dict, Callable, Any
from functools import wraps
import time

# 配置日志记录器
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class SentimentAnalyzer:
    """情感分析模块：负责分析面试过程中候选人的情绪状态"""

    def __init__(self):
        logging.info("Initializing Sentiment Analyzer...")

    def analyze_sentiment(self, transcript: str) -> Dict[str, float]:
        """模拟情感分析"""
        sentiment_scores = {
            "positive": random.uniform(0.2, 0.7),
            "negative": random.uniform(0.1, 0.5),
            "neutral": random.uniform(0.3, 0.6)
        }
        logging.info(f"Analyzed sentiment: {sentiment_scores}")
        return sentiment_scores


class BehaviorAnalyzer:
    """行为模式分析模块：分析候选人的回答模式和行为倾向"""

    def __init__(self):
        logging.info("Initializing Behavior Analyzer...")

    def analyze_behavior(self, responses: List[str]) -> Dict[str, float]:
        """模拟行为分析"""
        behavior_scores = {
            "confidence": random.uniform(0.5, 0.9),
            "hesitation": random.uniform(0.1, 0.4),
            "proactiveness": random.uniform(0.4, 0.8)
        }
        logging.info(f"Analyzed behavior: {behavior_scores}")
        return behavior_scores


class InterviewAnalysis:
    """面试分析模块：结合情感与行为分析，生成面试报告"""

    def __init__(self, sentiment_analyzer: SentimentAnalyzer, behavior_analyzer: BehaviorAnalyzer):
        self.sentiment_analyzer = sentiment_analyzer
        self.behavior_analyzer = behavior_analyzer

    def generate_interview_report(self, transcript: str, responses: List[str]) -> Dict[str, Any]:
        """综合分析情感和行为数据，生成面试报告"""
        sentiment = self.sentiment_analyzer.analyze_sentiment(transcript)
        behavior = self.behavior_analyzer.analyze_behavior(responses)
        overall_score = self._calculate_overall_score(sentiment, behavior)
        report = {
            "sentiment": sentiment,
            "behavior": behavior,
            "overall_score": overall_score
        }
        logging.info(f"Generated interview report: {report}")
        return report

    # 修复：缩进退回类内部，作为成员方法
    def _calculate_overall_score(self, sentiment: Dict[str, float], behavior: Dict[str, float]) -> float:
        """计算综合评分，权重分配给情感和行为"""
        score = (
                0.5 * sentiment["positive"] +
                0.3 * behavior["confidence"] -
                0.2 * behavior["hesitation"]
        )
        return round(score, 2)


# 人员面试数据
transcript = "我认为我在团队协作和项目管理方面有很强的能力，但我也希望能不断提升技术技能。"
responses = [
    "我很乐意接受挑战，并喜欢探索新技术。",
    "在过去的项目中，我会根据情况调整策略。",
    "我认为团队合作是取得成功的关键。"
]


# 性能监控装饰器
def performance_monitor(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time
        logging.info(f"{func.__name__} executed in {elapsed:.2f}s")
        return result

    return wrapper


@performance_monitor
def main():
    """主程序入口，进行面试情感与行为分析并生成报告"""
    sentiment_analyzer = SentimentAnalyzer()
    behavior_analyzer = BehaviorAnalyzer()
    analysis = InterviewAnalysis(sentiment_analyzer, behavior_analyzer)
    report = analysis.generate_interview_report(transcript, responses)
    print("面试报告：\n", report)


if __name__ == "__main__":
    main()
