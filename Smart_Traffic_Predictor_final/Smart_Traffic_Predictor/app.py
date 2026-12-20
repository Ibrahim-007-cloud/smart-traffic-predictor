from pathlib import Path
from datetime import timedelta, datetime, time
import pandas as pd
import streamlit as st
import altair as alt
from analysis import hypothesis_tests
from predictor import train_model, predict

st.set_page_config(page_title='Smart Traffic Predictor', page_icon='🚗', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1200px; padding-top: 2.5rem;}
[data-testid="stSidebar"] {background: #eef4fa;}
[data-testid="stSidebar"] * {color: #17324d;}
[data-testid="stMetric"] {border: 1px solid #d6e3ed; border-radius: 12px; padding: 16px; background: #f5f9fc; color: #17324d;}
[data-testid="stMetric"] * {color: #17324d;}
.hero {background: linear-gradient(110deg,#123451,#087f8c); color:white; padding:28px; border-radius:16px; margin-bottom:16px;}
.hero h1 {color:white; font-size:2rem; margin:0; padding:0;}
.hero p {color:#e1f5f7; margin:8px 0 0;}
</style>''', unsafe_allow_html=True)

df = pd.read_csv(Path(__file__).with_name('data.csv'))
late = df.Late
heavy = df.Traffic == 'Heavy'
colors = ['#087f8c', '#e59a35']
traffic_order = ['Light','Moderate','Heavy']
st.sidebar.title('🚗 Smart Traffic')
st.sidebar.caption('AIR UNIVERSITY · BSIT')
page = st.sidebar.radio('Navigation',['Home','Dataset','Statistical Analysis','Hypothesis Testing','Traffic Predictor'])
st.sidebar.divider()
st.sidebar.caption('Probability & Statistics | MA-301')
st.sidebar.info('200 simulated trips • Academic demonstration')
st.markdown(f'<div class="hero"><h1>{page if page != "Home" else "Smart Traffic and Late Arrival Predictor"}</h1><p>Probability &amp; Statistics · Air University</p></div>', unsafe_allow_html=True)
st.caption('SIMULATED DATA • Educational demonstration, not actual student survey results.')

def arrival_chart():
    counts = pd.DataFrame({'Status':['On time','Late'], 'Trips':[int((~late).sum()),int(late.sum())]})
    return alt.Chart(counts).mark_arc(innerRadius=65).encode(theta='Trips:Q',color=alt.Color('Status:N',scale=alt.Scale(domain=['On time','Late'],range=colors)),tooltip=['Status','Trips']).properties(height=280)

def traffic_chart():
    rates = df.groupby('Traffic').Late.mean().reset_index(name='Rate')
    return alt.Chart(rates).mark_bar(cornerRadiusTopLeft=5,cornerRadiusTopRight=5).encode(x=alt.X('Traffic:N',sort=traffic_order,title='Traffic condition'),y=alt.Y('Rate:Q',title='Late-arrival proportion',axis=alt.Axis(format='%'),scale=alt.Scale(domain=[0,1])),color=alt.Color('Traffic:N',scale=alt.Scale(domain=traffic_order,range=['#087f8c','#e59a35','#c44949']),legend=None),tooltip=['Traffic',alt.Tooltip('Rate:Q',format='.2%')]).properties(height=280)

if page == 'Home':
    st.write('Explore how distance, transportation and traffic relate to travel time and late arrivals.')
    a,b,c,d = st.columns(4)
    a.metric('Simulated trips',len(df)); b.metric('Mean travel time',f'{df.Duration.mean():.2f} min'); c.metric('Late arrivals',f'{late.mean():.1%}'); d.metric('On-time trips',int((~late).sum()))
    a,b = st.columns(2)
    with a:
        st.subheader('Arrival status'); st.altair_chart(arrival_chart(),width='stretch')
    with b:
        st.subheader('Late arrivals by traffic'); st.altair_chart(traffic_chart(),width='stretch')
    st.subheader('Project team')
    st.table(pd.DataFrame({'Member':['M. Nouman Ashraf','Abdul Kareem','Ibrahim Sarwar','M. Kamran Saleem'],'Roll number':['2502124','2502150','2504521','2504616'],'Responsibility':['Probability, conditional probability, Bayes','Correlation, regression, predictor','Dataset and descriptive statistics','Hypothesis testing (Z, T, Chi-square)']}))
    st.info('Objective: demonstrate how statistical methods can support travel planning under assumed traffic conditions.')
elif page == 'Dataset':
    st.subheader('Explore the simulated trips')
    a,b=st.columns(2)
    transport=a.multiselect('Transport',sorted(df.Transport.unique()),default=sorted(df.Transport.unique()))
    traffic=b.multiselect('Traffic',traffic_order,default=traffic_order)
    display=df[df.Transport.isin(transport)&df.Traffic.isin(traffic)].copy()
    for col in ['Departure','Arrival','Class Time']:
        display[col]=display[col].map(lambda m:f'{m//60:02d}:{m%60:02d}')
    display['Late']=display.Late.map({True:'Late',False:'On time'})
    display=display.rename(columns={'Distance':'Distance (km)','Duration':'Duration (min)','Late':'Arrival status'})
    st.caption(f'Showing {len(display)} of {len(df)} records. Times use a 24-hour clock.')
    st.dataframe(display,hide_index=True,width='stretch')
    st.download_button('Download original dataset (CSV)',df.to_csv(index=False),'data.csv','text/csv')
    st.info('Duration = arrival time − departure time. A trip is late when arrival is after class time. Filters only change this table, not the analysis.')
elif page == 'Statistical Analysis':
    s=df.Duration
    t1,t2,t3=st.tabs(['Descriptive statistics','Probability & Bayes','Correlation'])
    with t1:
        st.subheader('Travel duration summary')
        st.table(pd.DataFrame({'Measure':['Mean','Median','Mode(s)','Sample variance','Sample standard deviation','Minimum','Maximum'],'Value':[f'{s.mean():.2f}',f'{s.median():.2f}',', '.join(map(str,s.mode())),f'{s.var():.2f}',f'{s.std():.2f}',str(s.min()),str(s.max())],'Unit':['min','min','min','min²','min','min','min'],'Meaning':['Average','Middle value','Most frequent value','Spread squared','Typical spread around mean','Shortest trip','Longest trip']}))
        st.latex(r'\bar{x}=\frac{\sum x_i}{n}\qquad s^2=\frac{\sum(x_i-\bar{x})^2}{n-1}\qquad s=\sqrt{s^2}')
        st.subheader('Average travel time by transport')
        means=df.groupby('Transport').Duration.mean().reset_index(name='Mean')
        st.altair_chart(alt.Chart(means).mark_bar(color='#087f8c').encode(x=alt.X('Transport:N',title='Transport method'),y=alt.Y('Mean:Q',title='Mean travel time (min)',scale=alt.Scale(zero=True)),tooltip=['Transport',alt.Tooltip('Mean:Q',format='.2f')]).properties(height=280),width='stretch')
        st.subheader('Distribution of travel duration')
        st.altair_chart(alt.Chart(df).mark_bar(color='#2879a8').encode(x=alt.X('Duration:Q',bin=alt.Bin(step=10),title='Travel duration (min)'),y=alt.Y('count():Q',title='Number of trips')).properties(height=250),width='stretch')
    with t2:
        st.subheader('Probability and conditional probability')
        a,b,c=st.columns(3)
        a.metric('P(Late)',f'{late.mean():.2%}'); b.metric('P(Heavy)',f'{heavy.mean():.2%}'); c.metric('P(Late | Heavy)',f'{late[heavy].mean():.2%}')
        st.write(f'{late.sum()} of {len(df)} trips were late; {(late & heavy).sum()} of {heavy.sum()} heavy-traffic trips were late.')
        st.latex(r'P(L\mid H)=\frac{P(L\cap H)}{P(H)}')
        st.subheader('Bayes’ theorem')
        st.latex(r'P(H\mid L)=\frac{P(L\mid H)P(H)}{P(L)}')
        st.metric('P(Heavy | Late)',f'{heavy[late].mean():.2%}')
        st.write('Among late trips, this is the fraction that experienced heavy traffic. It is different from the chance of being late during heavy traffic.')
        st.altair_chart(traffic_chart(),width='stretch')
    with t3:
        st.subheader('Distance versus travel duration')
        st.metric('Pearson correlation (r)',f'{df.Distance.corr(s):.3f}')
        points=alt.Chart(df).mark_circle(size=55,opacity=.65,color='#2879a8').encode(x=alt.X('Distance:Q',title='Distance (km)'),y=alt.Y('Duration:Q',title='Travel duration (min)'),tooltip=['Distance','Duration','Transport','Traffic'])
        line=points.transform_regression('Distance','Duration').mark_line(color='#e59a35',size=3)
        st.altair_chart((points+line).properties(height=360),width='stretch')
        st.write('The positive correlation indicates longer simulated trips generally take more time. The line is a simple visual trend; the predictor also uses transport and traffic.')
elif page == 'Hypothesis Testing':
    st.info('Significance level α = 0.05. Reject H₀ when p-value < 0.05. Results describe the simulation only.')
    results,table,expected=hypothesis_tests(df)
    results['Decision']=results['p-value'].map(lambda p:'Reject H₀' if p<.05 else 'Fail to reject H₀')
    show=results.copy(); show['Statistic']=show.Statistic.map(lambda x:f'{x:.4f}'); show['p-value']=show['p-value'].map(lambda x:f'{x:.4g}')
    st.dataframe(show,hide_index=True,width='stretch')
    with st.expander('1. One-proportion Z-test',expanded=True):
        st.write('H₀: p = 0.25. H₁: p > 0.25. The 25% benchmark is assumed.')
        st.latex(r'z=\frac{\hat p-p_0}{\sqrt{p_0(1-p_0)/n}}')
        st.write('Conclusion: evidence that the simulated late-arrival proportion exceeds 25%.' if results.iloc[0]['p-value']<.05 else 'Conclusion: insufficient evidence that the proportion exceeds 25%.')
    with st.expander('2. Welch independent-samples T-test',expanded=True):
        st.write('H₀: car and motorcycle mean times are equal. H₁: they differ.')
        st.latex(r't=\frac{\bar{x}_1-\bar{x}_2}{\sqrt{s_1^2/n_1+s_2^2/n_2}}')
        st.write('Conclusion: evidence of different mean times.' if results.iloc[1]['p-value']<.05 else 'Conclusion: insufficient evidence of different mean times; this does not prove equality.')
        st.caption('This comparison does not control for distance. Welch test allows unequal variances.')
    with st.expander('3. Chi-square test of independence',expanded=True):
        st.write('H₀: traffic and lateness are independent. H₁: they are associated.')
        st.latex(r'\chi^2=\sum\frac{(O-E)^2}{E}')
        st.write('Observed frequencies'); st.table(table.rename(columns={False:'On time',True:'Late'}))
        st.write(f'Minimum expected frequency: {expected.min():.2f} (above 5).')
        st.write('Conclusion: evidence of an association between traffic and lateness in the simulation.' if results.iloc[2]['p-value']<.05 else 'Conclusion: insufficient evidence of an association.')
else:
    st.subheader('Plan your journey')
    model,columns,residuals,mae=train_model(df)
    a,b=st.columns(2)
    with a:
        distance=st.slider('Distance (km)',2,40,15)
        transport=st.selectbox('Transport',sorted(df.Transport.unique()))
        traffic=st.selectbox('Traffic',traffic_order)
    with b:
        departure=st.time_input('Departure time',time(7,45))
        class_time=st.time_input('Class time',time(8,30))
    available=class_time.hour*60+class_time.minute-departure.hour*60-departure.minute
    minutes,risk,allowance=predict(model,columns,residuals,distance,transport,traffic,available)
    arrival=datetime.combine(datetime.today(),departure)+timedelta(minutes=round(minutes))
    recommended=datetime.combine(datetime.today(),class_time)-timedelta(minutes=allowance)
    a,b,c=st.columns(3)
    a.metric('Predicted travel time',f'{minutes:.0f} min'); b.metric('Estimated arrival',arrival.strftime('%I:%M %p')); c.metric('Estimated late risk',f'{risk:.0%}')
    if risk>=.5: st.error('High estimated risk — consider leaving earlier.')
    elif risk>=.2: st.warning('Moderate estimated risk — allow additional travel time.')
    else: st.success('Low estimated risk — delays are still possible.')
    st.progress(float(risk),text=f'Estimated late-arrival risk: {risk:.0%}')
    st.metric('Suggested departure',recommended.strftime('%I:%M %p')+(' (previous day)' if recommended.date()<datetime.today().date() else ''))
    st.caption('Risk display thresholds (20% and 50%) are chosen for this interface, not validated safety thresholds.')
    with st.expander('How the prediction works',expanded=True):
        st.latex(r'\hat T=\beta_0+\beta_1D+\text{transport effects}+\text{traffic effects}')
        st.write(f'Held-out mean absolute error: {mae:.2f} minutes. The model trains on 150 simulated trips and evaluates on 50.')
        st.write('Risk is the fraction of held-out residuals exceeding the available time margin. Suggested departure uses the 90th percentile residual. This is a rough pooled estimate, not a calibrated real-world probability. Assumes same-day travel.')
