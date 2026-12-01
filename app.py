import streamlit as st
import pandas as pd
import plotly.express as px
from mmg.data import load_ticks, sample_ticks
from mmg.analysis import digit_summary, transition_matrix, lag_correlations, walk_forward_parity, contract_baseline, expected_value

st.set_page_config(page_title="MMG Market Intelligence", page_icon="📊", layout="wide")
st.title("📊 MMG Market Intelligence")
st.caption("Independent tick-data research • No account login • No trade execution")

st.warning("Research prototype. Sample data is synthetic and is NOT MMG market data. Predictions are experimental, not betting advice.")

uploaded = st.file_uploader("Upload tick-history CSV", type=["csv"])
if uploaded:
    try:
        data = load_ticks(uploaded)
        source_label = "Uploaded CSV"
    except Exception as exc:
        st.error(str(exc))
        st.stop()
else:
    if st.button("Load sample data"):
        st.session_state["use_sample"] = True
    if not st.session_state.get("use_sample", True):
        st.info("Upload a CSV or load sample data to begin.")
        st.stop()
    data = sample_ticks()
    source_label = "Synthetic demonstration data"

symbols = sorted(data["symbol"].unique())
symbol = st.selectbox("Index", symbols)
df = data[data["symbol"] == symbol].sort_values("timestamp").reset_index(drop=True)
digits = df["digit"].astype(int).to_numpy()
summary = digit_summary(digits)

c1,c2,c3,c4 = st.columns(4)
c1.metric("Ticks", f"{summary['n']:,}")
c2.metric("Even frequency", f"{summary['even_rate']:.2%}" if summary["even_rate"] is not None else "—")
c3.metric("Chi-square p-value", f"{summary['chi2_p']:.4g}" if summary["chi2_p"] is not None else "—")
c4.metric("Data source", source_label)

st.subheader("Last-digit distribution")
freq = pd.DataFrame({"Digit": list(range(10)), "Count": summary["counts"], "Frequency": summary["frequencies"]})
fig = px.bar(freq, x="Digit", y="Frequency", hover_data=["Count"], title="Observed digit frequencies")
fig.add_hline(y=0.1, line_dash="dash", annotation_text="Uniform baseline: 10%")
st.plotly_chart(fig, use_container_width=True)

left,right = st.columns(2)
with left:
    st.subheader("Uniformity test")
    st.write(f"Chi-square statistic: **{summary['chi2']:.3f}**" if summary["chi2"] is not None else "Insufficient data")
    st.write(f"p-value: **{summary['chi2_p']:.5f}**" if summary["chi2_p"] is not None else "")
    st.write(f"Even: {summary['even']:,} | Odd: {summary['odd']:,}")
    st.write(f"Parity exact-test p-value: {summary['parity_p']:.5f}" if summary["parity_p"] is not None else "")
    st.caption("A small p-value suggests a deviation in this sample; it does not establish that the next digit is predictable.")
with right:
    st.subheader("Serial dependence")
    lag = lag_correlations(digits)
    st.plotly_chart(px.bar(lag, x="lag", y="correlation", title="Digit autocorrelation by lag"), use_container_width=True)

st.subheader("Digit transition probabilities")
counts, probs = transition_matrix(digits)
heat = pd.DataFrame(probs, index=[f"From {i}" for i in range(10)], columns=[str(i) for i in range(10)])
st.plotly_chart(px.imshow(heat, text_auto=".2f", aspect="auto", color_continuous_scale="Blues",
                          labels=dict(x="Next digit", y="Previous digit", color="Probability")),
                use_container_width=True)

st.subheader("Walk-forward parity benchmark")
st.caption("Uses only the preceding training window to choose the more frequent parity, then tests on the next unseen block.")
train_size = st.number_input("Training window (ticks)", min_value=100, max_value=100000, value=1000, step=100)
test_size = st.number_input("Test block (ticks)", min_value=50, max_value=50000, value=500, step=50)
gross = st.number_input("Gross winning return per 1 unit stake (including stake)", min_value=1.01, max_value=10.0, value=1.98, step=0.01)
if len(digits) <= train_size:
    st.info(f"Need more than {train_size:,} ticks for this backtest.")
else:
    results = walk_forward_parity(digits, int(train_size), int(test_size), gross)
    if not results.empty:
        total_wins = int(results["wins"].sum())
        total_n = int(results["test_n"].sum())
        hit = total_wins / total_n
        st.metric("Out-of-sample hit rate", f"{hit:.2%}", f"{total_wins:,} wins / {total_n:,} tests")
        st.metric("Estimated net return per unit staked", f"{expected_value(hit, gross):.4f}")
        st.dataframe(results, use_container_width=True, hide_index=True)

st.subheader("Probability baselines")
contract = st.selectbox("Contract type", ["Even/Odd", "Match a chosen digit", "Differ a chosen digit", "Over 1", "Under 8", "Over 2", "Under 7"])
baseline = contract_baseline(contract)
st.write(f"Uniform-digit baseline for **{contract}**: **{baseline:.1%}**")
st.caption("The actual break-even hit rate depends on the gross payout. For a gross multiplier M, break-even = 1/M.")

st.subheader("Raw tick preview")
st.dataframe(df.tail(30), use_container_width=True, hide_index=True)
st.download_button("Download cleaned data", data=df.to_csv(index=False), file_name="cleaned_ticks.csv", mime="text/csv")
