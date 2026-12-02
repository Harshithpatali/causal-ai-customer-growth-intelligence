import pandas as pd

from causal_ai.retail_data import load_online_retail_ii


def test_loader_normalizes_sales_cancellations_returns_and_missing_customers(tmp_path, monkeypatch):
    raw = pd.DataFrame({
        "Invoice": ["1001", "C1002", "1003", "1004", "1005"],
        "StockCode": ["A", "A", "B", "C", "D"],
        "Description": ["Item A", "Item A", "Item B", "Item C", "Item D"],
        "Quantity": [2, 2, -1, 1, 1],
        "InvoiceDate": pd.to_datetime([
            "2011-01-01", "2011-01-02", "2011-01-03", "2011-01-04", "2011-01-05"
        ]),
        "Price": [10, 10, 10, 0, 1000],
        "Customer ID": [12345, 12345, 12345, 12345, None],
        "Country": ["United Kingdom"] * 5,
    })
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: {"Sheet1": raw})
    path = tmp_path / "online_retail_II.xlsx"
    path.write_bytes(b"workbook-placeholder")

    transactions, profile = load_online_retail_ii(path=path, download=False)

    assert len(transactions) == 3
    assert transactions["customer_id"].nunique() == 1
    assert transactions["customer_id"].iloc[0] == "12345"
    assert transactions["line_net_revenue"].sum() == -10
    assert transactions["line_refund_value"].sum() == 30
    assert transactions["is_cancellation"].sum() == 1
    assert profile["license"] == "CC BY 4.0"
    assert profile["rows_missing_customer_id"] == 1
    assert profile["rows_excluded_by_validation"] == 2
    assert profile["duplicate_source_rows"] == 0
    assert profile["missing_by_column"]["customer_id"] == 1
    assert "quantity" in profile["source_dtypes"]
    price_profile = next(
        item for item in profile["numeric_outlier_profile"]
        if item["column"] == "unit_price"
    )
    assert price_profile["outlier_count"] == 1
    assert profile["currency"] == "GBP"
