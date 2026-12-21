"""Запуск из InfoExpert после формирования множеств: %run -i InfoExpert_Venn.py"""
import plotly.graph_objects as go
import pandas as pd

def compare_sources(language, catalog, index):
    parts = [
        ("Только внутренний язык", language - catalog - index),
        ("Только каталог", catalog - language - index),
        ("Только указатель", index - language - catalog),
        ("Язык и каталог без указателя", (language & catalog) - index),
        ("Язык и указатель без каталога", (language & index) - catalog),
        ("Каталог и указатель вне языка", (catalog & index) - language),
        ("Все три источника", language & catalog & index)
    ]
    total = len(language | catalog | index)
    assert sum(len(s) for _, s in parts) == total
    fig = go.Figure()
    for x, y, color in [(5,5.4,'#3182ce'), (3.6,3,'#00a486'), (6.4,3,'#ed9335')]:
        fig.add_shape(type='circle', x0=x-2.55, x1=x+2.55, y0=y-2.55, y1=y+2.55,
                      fillcolor=color+'', opacity=.32, line=dict(color=color,width=3))
    def label(x,y,text,color,size):
        fig.add_annotation(x=x,y=y,text=text,showarrow=False,
                           font=dict(size=size,color=color),xanchor='center',yanchor='middle')
    label(5,8.35,f'<b>Внутренний язык · {len(language)}</b>','#20568c',16)
    label(2.4,.15,f'<b>Каталог функций · {len(catalog)}</b>','#007666',15)
    label(7.6,.15,f'<b>Указатель · {len(index)}</b>','#a95509',15)
    coords=[(5,6.65),(2.35,2.4),(7.65,2.4),(3.36,4.52),(6.64,4.52),(5,2.02),(5,3.8)]
    for (name,pages),(x,y) in zip(parts,coords):
        fig.add_trace(go.Scatter(x=[x],y=[y],mode='markers+text',
            marker=dict(size=43,color='rgba(255,255,255,0.65)'),
            text=[f'<b>{len(pages)}</b>'],textfont=dict(size=19,color='#142e43'),
            hovertemplate=f'{name}<br>Страниц — {len(pages)}<extra></extra>'))
    fig.update_layout(title=dict(text=f'Охват справки · {total} уникальных страниц',x=.5,xanchor='center'),
        xaxis=dict(range=[0,10],visible=False),yaxis=dict(range=[-.25,8.8],visible=False,scaleanchor='x'),
        height=650,showlegend=False,plot_bgcolor='white',font=dict(family='Arial',color='#142e43'),
        margin=dict(l=12,r=12,t=60,b=56))
    fig.add_annotation(x=.5,y=-.06,xref='paper',yref='paper',text='Размеры областей условны. Числа показывают количество уникальных страниц.',
                       showarrow=False,font=dict(size=12))
    fig.write_html('InfoExpert_Venn.html',include_plotlyjs=True,config={'displaylogo':False})
    fig.show(config={'displaylogo':False})
    return pd.DataFrame([{'Область':name,'Страниц':len(s),'Адреса':sorted(s)} for name,s in parts])

venn_df = compare_sources(language_pages, functions_pages, dictionary_pages)
print(venn_df[['Область','Страниц']].to_string(index=False))
extra_pages = (functions_pages | dictionary_pages) - language_pages
print('Дополнительных страниц за пределами языка:', len(extra_pages))
print(sorted(extra_pages))
