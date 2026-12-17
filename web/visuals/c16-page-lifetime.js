GPUFigures.add({
  id:'c16-page-lifetime',
  title:'When can the loader reuse pages 0 and 1?',
  printCaption:'The KV store releases pages 0 and 1 after reading them. The loader can prefetch the MLP there while the store finishes writing its destination.',
  controls:[{label:'KV store',options:['Reading source','Source released','Writes complete'],initial:1}],
  height:311,
  render([stage],{text,rect,line,block,arrow,C}){
    let svg=text(16,21,'13 pages × 16 KiB',21,C.ink,'start',700)
      +text(624,21,'208 KiB + 19 KiB fixed',19,C.muted,'end',600);
    for(let j=0;j<13;j++){
      const x=16+47*j;
      const color=j<2?stage?C.teal:C.orange:j<7?C.blue:C.purple;
      svg+=block(x,51,43,39,j,color,C.paper,19);
    }
    svg+=text(61,112,stage?'MLP':'KV',19,stage?C.teal:C.orange,'middle',700)
      +text(225,112,'GQA softmax',19,C.blue,'middle',700)
      +text(484,112,'O-Proj weights',19,C.purple,'middle',700)
      +line(16,136,624,136,C.rule)
      +text(16,162,'Pages 0–1',18,C.ink,'start',600)
      +text(16,211,'KV store',18,C.ink,'start',600);
    const cells=[
      ['KV source','MLP prefetch','MLP prefetch'],
      ['Read source','Writes pending','Writes done']
    ];
    for(let j=0;j<3;j++) {
      const left=136+j*163;
      const color=j===0||j===1&&stage===1?C.orange:C.teal;
      for(let r=0;r<2;r++){
        const ink=r?color:j?C.teal:C.orange;
        svg+=block(left,144+r*49,159,36,cells[r][j],j===stage?ink:C.faint,j===stage?C.paper:C.muted,18);
      }
    }
    svg+=arrow(138,246,620,246,C.muted)
      +text(320,281,['The MLP must wait for the source pages.','The MLP can load. KV publication must wait.','The storer can publish the completed KV data.'][stage],20,C.ink,'middle',650);
    return {svg,note:['The storer still needs both pages. The five softmax pages and six weight pages occupy the rest.','A read wait frees the shared source after the storer releases it. It gives no guarantee that the KV writes have finished.','After a full wait and synchronization of the writers, a GPU-scope release can publish the destination to the consumer.'][stage]};
  }
});
