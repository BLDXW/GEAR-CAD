"""Build a human-readable case index from the frozen results and aggregate CSVs."""
from pathlib import Path
import sys,csv,json
from collections import Counter

def tables(r,out):
    read=lambda p:json.loads(p.read_bytes())
    rows=lambda file:list(csv.DictReader((out/file).open(encoding='utf-8-sig')))
    table=rows('diagnosis66.csv')
    lines=['# 冻结实验逐件索引','',
           '各项判断均来自 1.4.2。拟合和验收栏为初值减终值，正数表示代理损失下降。秩为末次报告的局部连续秩，可能仅覆盖一个分块。Δ 按原始未舍入分数计算。字段列显示提交步长绝对值最大的两个非零分量，数值是优化坐标，不是毫米。面号仅属于本次局部几何。','',
           '表中 T 表示预算截止，S 表示待复核结构路线。完整 ID、剖面、代理、对齐几何、时间和渲染记录见 [原表](diagnosis66.csv)。']
    for group in ('改善','持平','退化'):
        lines.extend(['','## '+group,'','|零件|初始→最终|Δ|拟合 / 验收|尝试 / 总数 / 秩|主变化及步长|高残差面|标记|证据与复查方向|',
                      '|---|---|---:|---|---|---|---|---|---|'])
        for a in table:
            if a['group']!=group:continue
            folder=r/'cases'/a['stem']/'native/gear'
            x=read(folder/'report.json');g=read(folder/'parameter_graph.json')
            q=x['log_parameters'];f=g['fields']
            changes=sorted([(z['id'],t) for z,t in zip(f,q) if abs(t)>1e-5],key=lambda a:-abs(a[1]))
            fields='、'.join('%s %+.3f'%(n,t) for n,t in changes[:2]) if len(q)==len(f) and not x['reparameterized_commit'] else '另表征'
            faces=x['structural_evidence'].get('localized_faces',[])
            marks=('T' if a['timeout']=='True' else '')+('S' if a['route']=='True' else '')
            famil=a['stem'].rsplit('_',2)[0]
            note=a['note']
            if float(a['angle_deg'])>.1:note+='，转角 %.1f°'%float(a['angle_deg'])
            if int(a['attempted'])>int(a['rank']) and int(a['attempted'])>0:note+='，核对分块秩和耦合'
            if a['group']=='持平' and float(a['initial'])>.95:note+='，初值接近上限'
            if a['group']=='改善' and float(a['aligned128_gain'])<0:note+='，对齐指标反向'
            if a['group']=='退化' and float(a['aligned128_gain'])>0:note+='，对齐指标改善'
            if a['timeout']=='True':note+='，%.0fs / %s 次渲染'%(float(a['seconds']),a['renders'])
            lines.append('|%s|%.4f→%.4f|%+.5f|%+.4f / %+.4f|%s / %s / %s|%s|%s|%s|%s|'%(famil,float(a['initial']),float(a['final']),float(a['delta']),float(a['fit_gain']),float(a['audit_gain']),a['attempted'],a['parameters'],a['rank'],fields or '—',','.join(str(face['face']) for face in faces[:2]) or '—',marks or '—',note))
    lines+=['','## 无可见输出的 30 件','','全部 HTTP 200，finish_reason 为 length，high 档，completion 为 12000。复杂度为图像代理，取值大表示轮廓和内部边缘相对前景面积更密集。','','|ID|推理|非推理差额|正文字数|复杂度|','|---|---:|---:|---:|---:|']
    for a in rows('tokens106.csv'):
        if a['finish']=='length':lines.append('|{stem}|{reasoning}|{nonreasoning}|{content_chars}|{complexity}|'.format(**a))
    (out/'CASES.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':tables(*map(Path,sys.argv[1:]))
