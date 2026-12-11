
import pandas as pd
import numpy as np

np.random.seed(21)

product_catalog = [
    "Laptop", "Mouse", "Keyboard", "Monitor",
    "Headphones", "Mobile", "Charger", "Tablet",
    "USB Cable", "Power Bank", "Speaker",
    "Smart Watch", "Camera", "Printer",
    "Notebook", "Pen", "Bag", "Bottle"
]

customer_records = []
purchase_records = []

for customer in range(1001, 1601):

    category = np.random.choice(
        ["Frequent", "Occasional", "High Value"],
        p=[0.40, 0.35, 0.25]
    )

    if category == "Frequent":
        purchase_count = np.random.randint(10, 22)
        spending_limit = 2500

    elif category == "High Value":
        purchase_count = np.random.randint(5, 14)
        spending_limit = 7000

    else:
        purchase_count = np.random.randint(2, 9)
        spending_limit = 1200

    total_revenue = 0

    for purchase in range(1, purchase_count + 1):

        invoice_id = f"INV{customer}_{purchase}"

        selected_products = np.random.choice(
            product_catalog,
            size=np.random.randint(2, 6),
            replace=False
        )

        amount = np.random.randint(
            200, spending_limit + 1
        )

        total_revenue += amount

        for item in selected_products:
            purchase_records.append({
                "Customer_ID": customer,
                "Invoice_ID": invoice_id,
                "Product_Name": item,
                "Purchase_Amount": amount
            })

    customer_records.append({
        "Customer_ID": customer,
        "Purchase_Count": purchase_count,
        "Total_Revenue": total_revenue,
        "Average_Purchase": round(
            total_revenue / purchase_count, 2
        ),
        "Customer_Category": category
    })

customer_data = pd.DataFrame(customer_records)
purchase_data = pd.DataFrame(purchase_records)

customer_data.to_csv(
    "customer_data.csv", index=False
)

purchase_data.to_csv(
    "purchase_data.csv", index=False
)

print("\nRetailSphere dataset created successfully!")
print("Customers:", len(customer_data))
print(
    "Invoices:",
    purchase_data["Invoice_ID"].nunique()
)
print("Purchase Records:", len(purchase_data))
