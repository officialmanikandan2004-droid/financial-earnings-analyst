"""Metric name -> XBRL concepts, in priority order (first one with a value wins).

Every entry is verified against the real AAPL / MSFT / TSLA FY2025 filings by
tests/test_xbrl.py (test_every_metric_resolves_or_is_documented).
"""

CONCEPTS = {
    "revenue": [
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        "us-gaap:Revenues",
    ],
    "cost_of_revenue": ["us-gaap:CostOfGoodsAndServicesSold", "us-gaap:CostOfRevenue"],
    "gross_profit": ["us-gaap:GrossProfit"],
    "operating_income": ["us-gaap:OperatingIncomeLoss"],
    "net_income": ["us-gaap:NetIncomeLoss", "us-gaap:ProfitLoss"],
    "rd_expense": ["us-gaap:ResearchAndDevelopmentExpense"],
    "sga_expense": ["us-gaap:SellingGeneralAndAdministrativeExpense"],
    "sales_marketing_expense": ["us-gaap:SellingAndMarketingExpense"],
    "ga_expense": ["us-gaap:GeneralAndAdministrativeExpense"],
    "operating_expenses": ["us-gaap:OperatingExpenses"],
    "pretax_income": [
        "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    ],
    "income_tax": ["us-gaap:IncomeTaxExpenseBenefit"],
    "eps_diluted": ["us-gaap:EarningsPerShareDiluted"],
    "eps_basic": ["us-gaap:EarningsPerShareBasic"],
    "total_assets": ["us-gaap:Assets"],
    "total_liabilities": ["us-gaap:Liabilities"],
    "stockholders_equity": ["us-gaap:StockholdersEquity"],
    "cash": ["us-gaap:CashAndCashEquivalentsAtCarryingValue"],
    "operating_cash_flow": ["us-gaap:NetCashProvidedByUsedInOperatingActivities"],
}
