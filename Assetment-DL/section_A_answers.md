# Section A — Concept Application (M9-A1)

## Question 1
Use `st.selectbox()` for the city dropdown, `st.slider()` for the delivery-time range, and `st.sidebar` with navigation controls such as `st.sidebar.radio()` for page navigation. Keeping navigation and filters in the sidebar leaves the main page clear for charts and metrics. It also gives users one consistent place to find controls and reduces clutter when many filters are available.

## Question 2
Plotly is suitable because it supports interactive charts with zooming, hover tooltips, legends, and interactive filtering. Streamlit's built-in `st.line_chart()` is simpler and does not provide the same level of customization. The two essential lines are:
```python
import streamlit as st
st.plotly_chart(fig, use_container_width=True)
```
Here, `fig` is the Plotly figure object.

## Question 3
First, train the scikit-learn model and save it with `joblib.dump(model, "delivery_model.pkl")`. In the Streamlit app, define a function decorated with `@st.cache_resource` and load the file inside it using `joblib.load()`. Create input widgets, convert the inputs into the same feature order and format used during training, call `model.predict()`, and display the result with `st.success()`. `st.cache_resource` prevents the model from being loaded again on every rerun, improving response time and avoiding repeated memory and loading costs.

## Question 4
Use **Softmax** in the output layer with three units. Softmax converts the three output scores into probabilities whose sum is 1, so they represent mutually exclusive classes (Standard, Priority, Express). Sigmoid treats each output independently and does not ensure that the three probabilities sum to 1.

## Question 5
Dropout randomly disables a fraction of hidden units during training, which prevents the network from relying too heavily on particular neurons. A common starting rate is 0.2–0.3. L2 regularization adds a penalty based on the squared size of weights to the loss function, encouraging smaller weights; a common starting strength is around `0.001`. For a dense multi-layer network with a large train/validation gap, I would first try Dropout around 0.3, then compare it with L2 or combine them if needed. The best value should be selected using validation performance.

## Question 6
A basic ANN with flattened pixels uses fully connected layers, so it does not naturally preserve the spatial relationship between nearby pixels and can require many parameters. A CNN uses convolutional filters that scan local image regions and share weights. Filters can learn edges, corners, textures, and later more complex visual patterns. This local connectivity and weight sharing make CNNs more efficient for image classification.
