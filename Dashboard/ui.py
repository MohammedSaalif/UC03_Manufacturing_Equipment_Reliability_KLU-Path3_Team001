import streamlit as st
import plotly.graph_objects as go

ink='#12273b'
teal='#07877d'
blue='#4866dc'
amber='#dd872a'
red='#da6554'
muted='#657589'

def theme():
    st.html("""<style>
    [data-testid=stMain]{background:#f5f7fa;color:#142538}
    [data-testid=stHeader]{background:transparent;height:2.5rem}
    [data-testid=stToolbar]{display:none}
    [data-testid=stSidebar]{background:#102335;min-width:238px!important;max-width:238px!important}
    [data-testid=stSidebarUserContent]{padding:0 6px}
    [data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:.22rem}
    [data-testid=stSidebar] button[kind]{justify-content:start;border:none;padding:8px 11px;min-height:40px;background:transparent;color:#cad6e2}
    [data-testid=stSidebar] button[kind] p{font-size:14px;font-weight:500}
    [data-testid=stSidebar] button[kind]:hover{background:#213d52;color:white}
    [data-testid=stSidebar] button[kind=primary]{background:#17474e;color:#74eee1;box-shadow:inset 3px 0 #49d4bc}
    [data-testid=stMainBlockContainer]{padding:2.35rem 2.5rem 3rem;max-width:1600px}
    [data-testid=stMain] [data-testid=stVerticalBlockBorderWrapper],[data-testid=stMain] [data-testid=stVerticalBlock][style*="border:"]{background:white;border-color:#dfe7ee!important;border-radius:15px}
    [data-testid=stMain] button[kind=primary]{background:#087c72;border-color:#087c72;color:white}
    [data-testid=stMain] button p{font-size:14px;font-weight:600}
    [data-testid=stMain] [data-testid=stCaptionContainer] p{color:#61748a;font-size:13px}
    [data-testid=stSidebarContent]{padding:0 8px!important}
    [data-testid=stSidebarHeader]{height:28px!important;margin:0!important;min-height:28px}
    [data-testid=stLayoutWrapper]>[data-testid=stVerticalBlock]:has(> [data-testid=stElementContainer]:first-child .panel-title){background:#fff;border-color:#dde6ed;border-radius:14px}
    .brand svg{min-width:36px}
    .brand{color:#fff;display:flex;gap:10px;align-items:center;font-weight:750;letter-spacing:-.7px;font-size:24px;margin:0 7px 6px}
    .brand small{color:#9bb2c5;font-size:11px;letter-spacing:.3px;display:block;font-weight:500}
    .side-label{margin:16px 12px 7px;color:#96adc2;font-size:10px;font-weight:700;letter-spacing:1.7px}
    .sidebox{margin:22px 6px 0;background:#1a3449;color:#d5e0ed;border:1px solid #2c475d;border-radius:11px;padding:15px;font-size:13px;line-height:1.7}
    .eyebrow{font-size:11px;color:#08776e;font-weight:750;letter-spacing:1.45px;text-transform:uppercase}
    .heading{color:#14283b;font-weight:730;font-size:32px;letter-spacing:-1.15px;line-height:1.18;margin:6px 0}
    .sub{color:#63758a;font-size:14px;line-height:1.5}
    .panel-title{font-weight:700;font-size:17px;letter-spacing:-.35px;color:#172d40}
    .kpi{background:white;border:1px solid #dfe7ee;box-shadow:0 2px 4px #22384e04;border-radius:14px;padding:16px 18px;min-height:128px}
    .kpi .lab{display:flex;align-items:center;justify-content:space-between;color:#536780;font-weight:600;font-size:13px}
    .kpi strong{display:block;color:#13283b;font-weight:710;font-size:clamp(22px,2.2vw,34px);letter-spacing:-1px;line-height:1.45}
    .kpi small{color:#63758a;font-size:12px}
    .flag{display:inline-block;padding:4px 9px;border-radius:6px;font-size:11px;font-weight:650;letter-spacing:.15px}
    .call{background:#e1f3f0;border:1px solid #c1e4df;color:#155d59;border-radius:10px;padding:13px 17px;font-size:14px;line-height:1.55}
    .legend{display:flex;align-items:center;gap:8px;font-size:13px;color:#536780}
    .legend i{height:10px;width:10px;border-radius:3px}
    .legend b{margin-left:auto;color:#162e44}
    @media(max-width:900px){[data-testid=stMainBlockContainer]{padding:3rem 1rem}.heading{font-size:26px}.kpi{padding:12px}}
    </style>""")

def title(t,sub=''):
    st.html(f'<div class="panel-title">{t}</div><div class="sub">{sub}</div>')

def call(t):
    st.html(f'<div class="call">{t}</div>')

def cards(items):
    for col,(name,value,note) in zip(st.columns(len(items)),items):
        color=[teal,blue,amber,'#7861c8'][items.index((name,value,note))%4]
        col.html(f'<div class="kpi"><div class="lab">{name}<span style="background:{color};width:8px;height:8px;border-radius:50%"></span></div><strong>{value}</strong><small>{note}</small></div>')

def plot(fig,height=245,legend=True):
    fig.update_layout(template='plotly_white',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Arial',color=muted,size=12),height=height,margin=dict(l=3,r=12,t=8,b=5),
        hovermode='x unified',showlegend=legend,legend=dict(orientation='h',y=1.04,x=0,yanchor='bottom'),
        hoverlabel=dict(bgcolor='white',font_color=ink))
    fig.update_xaxes(showgrid=False,zeroline=False,fixedrange=True)
    fig.update_yaxes(gridcolor='#e8eef4',zeroline=False,fixedrange=True)
    st.plotly_chart(fig,theme=None,config={'displayModeBar':False,'scrollZoom':False},width='stretch')

def line(x,y,name,color,area=False,fmt='.1%'):
    return go.Scatter(x=x,y=y,name=name,mode='lines',line=dict(color=color,width=2.4),
         fill='tozeroy' if area else None,fillcolor='rgba(9,144,131,.09)',hovertemplate='%{y:'+fmt+'}<extra></extra>')

def donut(labels,values,colors,center,desc):
    fig=go.Figure(go.Pie(labels=labels,values=values,sort=False,hole=.78,marker=dict(colors=colors,line=dict(color='white',width=3)),
          textinfo='none',hovertemplate='%{label} · %{value:,} (%{percent})<extra></extra>'))
    fig.add_annotation(x=.5,y=.5,text=f'<b>{center}</b><br><span style="font-size:12px;color:#607288">{desc}</span>',
          font=dict(size=23,color=ink),showarrow=False)
    plot(fig,161,False)
    st.html(''.join(f'<div class="legend"><i style="background:{c}"></i>{l}<b>{n:,}</b></div>' for c,l,n in zip(colors,labels,values)))
