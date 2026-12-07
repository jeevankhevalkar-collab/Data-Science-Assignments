import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Coaching Class Explorer",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Ahmedabad Coaching Class Explorer")
st.write("Upload a coaching CSV file to explore student performance and attendance.")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a CSV file to get started.")
else:
    try:
        df = pd.read_csv(uploaded_file)

        # Dataset information
        st.subheader("Dataset Information")
        row_count, column_count = df.shape
        info_col1, info_col2 = st.columns(2)
        info_col1.metric("Rows", row_count)
        info_col2.metric("Columns", column_count)

        # Preview row count
        preview_rows = st.number_input(
            "Number of rows to preview",
            min_value=5,
            max_value=50,
            value=10,
            step=1
        )

        st.subheader("Data Preview")
        st.write(df.head(int(preview_rows)))

        # Required columns for the explorer
        required = {"batch", "attendance_pct", "fees_paid"}
        missing = required - set(df.columns)

        if missing:
            st.error(
                "This CSV cannot be used in the explorer. "
                "Missing required columns: "
                + ", ".join(sorted(missing))
            )
            st.stop()

        st.divider()
        st.subheader("Student Filters")

        filter_col1, filter_col2, filter_col3 = st.columns(3)

        with filter_col1:
            batch_filter = st.selectbox(
                "Select batch",
                ["All", "Morning", "Evening", "Weekend"]
            )

        with filter_col2:
            min_attendance = st.slider(
                "Minimum attendance (%)",
                min_value=50,
                max_value=100,
                value=50
            )

        with filter_col3:
            fees_filter = st.radio(
                "Fees paid",
                ["All", "Yes", "No"],
                horizontal=True
            )

        # Boolean masks and .loc filtering (no query())
        mask = pd.Series(True, index=df.index)

        if batch_filter != "All":
            mask = mask & (df["batch"] == batch_filter)

        mask = mask & (df["attendance_pct"] >= min_attendance)

        if fees_filter != "All":
            mask = mask & (df["fees_paid"] == fees_filter)

        filtered_df = df.loc[mask]

        st.subheader("Filtered Students")
        st.write(filtered_df)
        st.write(
            f"Showing {len(filtered_df)} of {len(df)} students"
        )

    except Exception as error:
        st.error(f"Unable to read this CSV file: {error}")
