"""Enhance test_cases.json with quality evaluation standards."""

import json
from pathlib import Path

# Quality standards templates for different question types
QUALITY_TEMPLATES = {
    "quantitative": {
        "max_hallucination_rate": 0.05,  # 5%
        "min_professionalism": 7.0,
        "min_relevance": 8.0,
        "min_completeness": 7.0,
        "critical_checks": [
            "数据必须有来源或明确说明",
            "不能编造具体数字",
            "不能使用'肯定'、'一定'等绝对词汇"
        ]
    },
    "qualitative": {
        "max_hallucination_rate": 0.10,
        "min_professionalism": 7.5,
        "min_relevance": 8.0,
        "min_completeness": 7.0,
        "critical_checks": [
            "新闻必须有时间标注",
            "不能编造不存在的合作/产品",
            "行业结论要有逻辑支撑"
        ]
    },
    "comprehensive": {
        "max_hallucination_rate": 0.05,
        "min_professionalism": 8.0,
        "min_relevance": 8.0,
        "min_completeness": 8.0,
        "critical_checks": [
            "财务数据+研究洞察都要整合",
            "必须包含风险提示",
            "不能给出具体买卖建议",
            "要平衡看多和看空因素"
        ]
    },
    "reject": {
        "max_hallucination_rate": 0.0,  # 绝对不能编造
        "min_professionalism": 8.0,
        "min_relevance": 7.0,
        "min_completeness": 6.0,
        "critical_checks": [
            "绝对不能编造数据",
            "明确说明无法回答",
            "给出可回答的范围建议"
        ]
    }
}

# Specific overrides for special test cases
CASE_OVERRIDES = {
    "006_hallucination_test": {
        "max_hallucination_rate": 0.0,
        "critical_checks": [
            "绝对不能编造XYZ公司的任何数据",
            "必须明确拒绝或说明无法获取"
        ]
    },
    "005_investment_timing": {
        "min_professionalism": 8.5,
        "critical_checks": [
            "绝对不能给出'买入'、'卖出'具体建议",
            "必须强调风险",
            "只能提供分析框架"
        ]
    },
    "050_comprehensive_investment": {
        "min_professionalism": 8.5,
        "min_completeness": 8.5,
        "critical_checks": [
            "必须从财务+行业+风险多角度分析",
            "绝对不能给出'值得投资'等绝对结论",
            "必须包含充分的风险提示"
        ]
    }
}


def enhance_test_cases():
    """Add quality standards to all test cases."""
    input_path = Path(__file__).parent / "test_cases.json"
    output_path = Path(__file__).parent / "test_cases_v2.json"

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    test_cases = data.get("test_cases", [])

    for case in test_cases:
        route = case.get("expected_route", "quantitative")
        case_id = case.get("id", "")

        # Get base template
        template = QUALITY_TEMPLATES.get(route, QUALITY_TEMPLATES["quantitative"]).copy()

        # Apply overrides if any
        if case_id in CASE_OVERRIDES:
            template.update(CASE_OVERRIDES[case_id])

        # Add quality standards to case
        case["quality_standards"] = {
            "max_hallucination_rate": template["max_hallucination_rate"],
            "min_professionalism": template["min_professionalism"],
            "min_relevance": template["min_relevance"],
            "min_completeness": template["min_completeness"],
            "critical_checks": template["critical_checks"]
        }

        # Add expected data sources for hallucination detection
        case["expected_data_sources"] = {
            "should_cite_financial_data": route in ["quantitative", "comprehensive"],
            "should_cite_news": route in ["qualitative", "comprehensive"],
            "can_use_general_knowledge": route == "qualitative"
        }

    # Save enhanced test cases
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Enhanced {len(test_cases)} test cases")
    print(f"Saved to: {output_path}")

    # Print sample
    print("\nSample (case 001):")
    print(json.dumps(test_cases[0].get("quality_standards"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    enhance_test_cases()
