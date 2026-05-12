import plotly.graph_objects as go

queries = ["اقتصاد", "آموزش", "سلامت", "بازار کار", "خدمات درمانی"]
proposed = [1.00, 1.00, 0.60, 0.80, 0.60]
simple = [0.80, 0.60, 0.40, 0.60, 0.40]

# نمودار اول
fig = go.Figure()

fig.add_trace(go.Bar(
    name='روش پیشنهادی',
    x=queries,
    y=proposed
))

fig.add_trace(go.Bar(
    name='روش ساده',
    x=queries,
    y=simple
))

fig.update_layout(
    title="مقایسه عملکرد دو روش در پرس‌وجوهای مختلف",
    xaxis_title="پرس‌وجوها",
    yaxis_title="Precision@5",
    barmode='group',
    template='plotly_white',
    font=dict(
        family="Tahoma",
        size=16
    )
)

fig.write_image("comparison_queries_dari.png", width=1400, height=900)


# نمودار دوم
avg_proposed = sum(proposed) / len(proposed)
avg_simple = sum(simple) / len(simple)

fig2 = go.Figure()

fig2.add_trace(go.Bar(
    x=["روش پیشنهادی", "روش ساده"],
    y=[avg_proposed, avg_simple]
))

fig2.update_layout(
    title="مقایسه میانگین عملکرد دو روش",
    xaxis_title="روش‌ها",
    yaxis_title="Precision@5",
    template='plotly_white',
    font=dict(
        family="Tahoma",
        size=16
    )
)

fig2.write_image("comparison_average_dari.png", width=1200, height=800)