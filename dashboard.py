
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="RetailSphere",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ RetailSphere")
st.subheader("Retail Customer Intelligence System")

st.markdown(
    "Analyze shopping behavior, customer groups "
    "and product purchasing patterns."
)

# ---------------- LOAD DATA ----------------

@st.cache_data
def get_data():
    customer_data = pd.read_csv("customer_data.csv")
    purchase_data = pd.read_csv("purchase_data.csv")
    return customer_data, purchase_data

try:
    customers, purchases = get_data()
except FileNotFoundError:
    st.error("Dataset files missing. Run data_builder.py first.")
    st.stop()

# ---------------- SIDEBAR ----------------

st.sidebar.title("Analysis Controls")

cluster_count = st.sidebar.slider(
    "Customer Groups",
    min_value=3,
    max_value=5,
    value=3
)

support_value = st.sidebar.slider(
    "Minimum Support",
    min_value=0.01,
    max_value=0.20,
    value=0.01,
    step=0.01
)

confidence_value = st.sidebar.slider(
    "Minimum Confidence",
    min_value=0.50,
    max_value=1.00,
    value=0.50,
    step=0.05
)

# ---------------- CUSTOMER CLUSTERING ----------------

st.markdown("---")
st.header("📊 Customer Intelligence")

features = customers[
    ["Purchase_Count", "Total_Revenue", "Average_Purchase"]
]

standardizer = StandardScaler()
normalized_data = standardizer.fit_transform(features)

cluster_model = KMeans(
    n_clusters=cluster_count,
    random_state=21,
    n_init=10
)

customers["Cluster"] = cluster_model.fit_predict(
    normalized_data
)

# Assign understandable names to the three clusters
spending_order = (
    customers.groupby("Cluster")["Total_Revenue"]
    .mean()
    .sort_values()
    .index.tolist()
)

segment_labels = {}

names = [
    "Value Seekers",
    "Regular Shoppers",
    "Premium Shoppers"
]

for index, cluster in enumerate(spending_order):
    if index < len(names):
        segment_labels[cluster] = names[index]
    else:
        segment_labels[cluster] = f"Customer Group {index + 1}"

customers["Segment"] = customers["Cluster"].map(
    segment_labels
)

# ---------------- OVERVIEW CARDS ----------------

st.header("Business Overview")

a, b, c, d = st.columns(4)

a.metric(
    "Total Customers",
    f"{len(customers):,}"
)

b.metric(
    "Total Revenue",
    f"₹{customers['Total_Revenue'].sum():,.0f}"
)

c.metric(
    "Total Invoices",
    f"{purchases['Invoice_ID'].nunique():,}"
)

d.metric(
    "Average Revenue",
    f"₹{customers['Total_Revenue'].mean():,.0f}"
)

# ---------------- VISUAL ANALYSIS ----------------

st.markdown("---")
st.header("Customer Group Analysis")

chart1, chart2 = st.columns(2)

with chart1:
    scatter = px.scatter(
        customers,
        x="Purchase_Count",
        y="Total_Revenue",
        color="Segment",
        hover_data=["Customer_ID"],
        title="Customer Segmentation Map"
    )

    st.plotly_chart(
        scatter,
        use_container_width=True
    )

with chart2:
    segment_data = (
        customers["Segment"]
        .value_counts()
        .reset_index()
    )

    segment_data.columns = ["Segment", "Customers"]

    pie = px.pie(
        segment_data,
        names="Segment",
        values="Customers",
        hole=0.45,
        title="Customer Group Distribution"
    )

    st.plotly_chart(
        pie,
        use_container_width=True
    )

# ---------------- CUSTOMER PROFILES ----------------

st.markdown("---")
st.header("📈 Segment Performance")

segment_profile = customers.groupby("Segment").agg(
    Total_Customers=("Customer_ID", "count"),
    Average_Revenue=("Total_Revenue", "mean"),
    Average_Purchases=("Purchase_Count", "mean"),
    Average_Basket_Value=("Average_Purchase", "mean")
).reset_index()

segment_profile = segment_profile.round(2)

st.dataframe(
    segment_profile,
    use_container_width=True
)

bar_chart = px.bar(
    segment_profile,
    x="Segment",
    y="Average_Revenue",
    color="Segment",
    title="Average Revenue by Customer Group"
)

st.plotly_chart(
    bar_chart,
    use_container_width=True
)

# ---------------- APRIORI ANALYSIS ----------------

st.markdown("---")
st.header("🛒 Product Association Discovery")

st.write(
    "Identify products frequently purchased together "
    "using the Apriori algorithm."
)

shopping_matrix = purchases.pivot_table(
    index="Invoice_ID",
    columns="Product_Name",
    values="Customer_ID",
    aggfunc="count",
    fill_value=0
)

shopping_matrix = shopping_matrix.gt(0)

frequent_products = apriori(
    shopping_matrix,
    min_support=support_value,
    use_colnames=True
)

if not frequent_products.empty:

    association = association_rules(
        frequent_products,
        metric="confidence",
        min_threshold=confidence_value
    )

    if not association.empty:

        association["Product_A"] = association[
            "antecedents"
        ].apply(
            lambda products: ", ".join(sorted(products))
        )

        association["Product_B"] = association[
            "consequents"
        ].apply(
            lambda products: ", ".join(sorted(products))
        )

        association = association.sort_values(
            by="lift",
            ascending=False
        )

        result_table = association[
            [
                "Product_A",
                "Product_B",
                "support",
                "confidence",
                "lift"
            ]
        ].copy()

        result_table.columns = [
            "Purchased Products",
            "Associated Products",
            "Support",
            "Confidence",
            "Lift"
        ]

        result_table = result_table.round(3)

        st.subheader("Top Product Association Rules")

        st.dataframe(
            result_table.head(15),
            use_container_width=True
        )

        rule_chart = px.bar(
            result_table.head(10),
            x="Confidence",
            y="Purchased Products",
            color="Lift",
            orientation="h",
            title="Product Purchase Relationships"
        )

        st.plotly_chart(
            rule_chart,
            use_container_width=True
        )

        # ---------------- RECOMMENDATIONS ----------------

        st.markdown("---")
        st.header("💡 Marketing Strategy")

        marketing_tips = {
            "Value Seekers":
                "Offer budget-friendly bundles, seasonal "
                "discounts and affordable product combinations.",

            "Regular Shoppers":
                "Use loyalty rewards, repeat-purchase offers "
                "and personalized product suggestions.",

            "Premium Shoppers":
                "Promote premium bundles, exclusive products "
                "and personalized shopping experiences."
        }

        for group, tip in marketing_tips.items():
            with st.expander(group):
                st.write(tip)

        st.subheader("Product-Based Suggestions")

        for _, row in result_table.head(5).iterrows():
            st.write(
                f"Customers purchasing **{row['Purchased Products']}** "
                f"may also purchase **{row['Associated Products']}**."
            )

    else:
        st.warning(
            "No association rules found. "
            "Try reducing minimum confidence."
        )

else:
    st.warning(
        "No frequent products found. "
        "Try reducing minimum support."
    )

# ---------------- CUSTOMER RECORDS ----------------

st.markdown("---")
st.header("👥 Customer Records")

selected_group = st.selectbox(
    "Filter Customer Group",
    ["All"] + sorted(customers["Segment"].unique())
)

if selected_group == "All":
    visible_customers = customers
else:
    visible_customers = customers[
        customers["Segment"] == selected_group
    ]

st.dataframe(
    visible_customers[
        [
            "Customer_ID",
            "Purchase_Count",
            "Total_Revenue",
            "Average_Purchase",
            "Segment"
        ]
    ],
    use_container_width=True
)

# ---------------- EXPORT REPORT ----------------

st.download_button(
    label="📥 Export Customer Report",
    data=customers.to_csv(index=False).encode("utf-8"),
    file_name="retailsphere_report.csv",
    mime="text/csv"
)

st.markdown("---")
st.caption(
    "RetailSphere | Smart Retail Analytics Dashboard"
)
