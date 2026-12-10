// A low-resolution animated set. All game decisions are also available as native buttons.
const ink = "#16342d", shadow = "#24453b", green = "#44705a", sage = "#80a077";
const ivory = "#f6eac4", brass = "#c28e51", gold = "#f1c779";
export const colors = ["#a9d9a2", "#edb97a", "#9bc9dc", "#d6aed7"];
const letters = ["A", "B", "C", "D"];
const stations = [118, 164, 210, 256];

const font = {
  A:"010101111101101", B:"110101110101110", C:"011100100100011", D:"110101101101110",
  E:"111100110100111", F:"111100110100100", G:"011100101101011", H:"101101111101101",
  I:"111010010010111", J:"001001001101010", K:"101101110101101", L:"100100100100111",
  M:"101111111101101", N:"101111111111101", O:"010101101101010", P:"110101110100100",
  Q:"010101101111011", R:"110101110101101", S:"011100010001110", T:"111010010010010",
  U:"101101101101111", V:"101101101101010", W:"101101111111101", X:"101101010101101",
  Y:"101101010010010", Z:"111001010100111"
};

export function createPressroom(canvas, onPick) {
  const ctx = canvas.getContext("2d");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let paused = reduced.matches;
  let stage = "gather", selected = [], order = [0, 1], winner = 0;
  let time = 0, elapsed = 10, swap = false, frame = 0, last = 0;
  const w = canvas.width, h = canvas.height;

  function rect(x,y,width,height,color) {
    ctx.fillStyle=color;
    ctx.fillRect(Math.round(x),Math.round(y),width,height);
  }
  function poly(points,color) {
    ctx.fillStyle=color;
    ctx.beginPath();
    points.forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.closePath(); ctx.fill();
  }
  function label(word,x,y,color,scale=1) {
    [...word].forEach((char,index) => {
      const pixels=font[char] || "";
      for (let i=0;i<15;i++) if (pixels[i]==="1")
        rect(x+(index*4+i%3)*scale,y+Math.floor(i/3)*scale,scale,scale,color);
    });
  }
  function tag(word,x,y) {
    rect(x,y,word.length*4+9,11,ink);
    rect(x+1,y+1,word.length*4+7,1,green);
    label(word,x+5,y+3,"#cfdfb0");
  }
  function gear(x,y,r,phase) {
    for(let i=0;i<8;i++) {
      const a=phase+i*Math.PI/4;
      rect(x+Math.cos(a)*r-2,y+Math.sin(a)*r-2,4,4,brass);
    }
    rect(x-r+2,y-3,2*r-3,7,brass); rect(x-3,y-r+2,7,2*r-3,brass);
    rect(x-2,y-2,5,5,ink); rect(x,y,2,2,ivory);
  }
  function wall() {
    rect(0,0,w,h,"#2f564a");
    for(let y=2;y<104;y+=10) for(let x=-24+(y%20?14:0);x<w;x+=31) {
      rect(x,y,14,1,"#355b50"); rect(x+13,y,1,3,"#355b50");
    }
    // Tall night windows, stepped rooftops and a brass mullion.
    for (const x of [12,107,202,297,392]) {
      rect(x,9,78,42,ink); rect(x+2,11,74,36,"#224247");
      for(let i=0;i<8;i++) {
        const height=(i*11+x)%14+3;
        rect(x+3+i*9,46-height,8,height,"#355757");
        rect(x+5+i*9,44-height,1,1,"#a9bd96");
        if(i%2===0) rect(x+4+i*9,13+(i*7)%12,1,1,"#98afa0");
      }
      rect(x+37,10,3,37,green); rect(x+2,30,74,2,green); rect(x-2,49,82,3,sage);
    }
    rect(0,2,w,4,"#24473b"); rect(0,3,w,1,green);
    rect(0,113,w,21,"#25473b"); rect(0,112,w,3,ink); rect(0,115,w,1,sage);
    for(let x=-10;x<w;x+=34) {rect(x,124,30,1,"#375748");rect(x+5,118,1,7,"#355344");}
  }
  function sheet(x,y,width,height,accent) {
    rect(x+2,y+2,width,height,ink); rect(x,y,width,height,ivory);
    rect(x+width-5,y,5,4,"#d3c89d"); rect(x+2,y+3,width-10,2,accent);
    for(let i=0;i<Math.floor((height-9)/4);i++)
      rect(x+3,y+8+4*i,width-6-(i%3===2?4:0),1,"#9b9d7b");
  }
  function agent(x,index,active) {
    const c=colors[index];
    const bob=Math.floor(Math.sin(time*3+index*1.5)*1.3);
    const y=76+bob;
    // Antenna, riveted faceplate and moving feet at the proofing desk.
    rect(x-2,y-10,2,7,ink); rect(x-3,y-11,4,3,active?gold:c);
    rect(x-10,y-4,21,15,ink); rect(x-9,y-5,18,13,c);
    rect(x-6,y-1,12,6,ink);
    const blink=(time+index*.47)%3.6<.16;
    rect(x-4,y+1,2,blink?1:3,ivory); rect(x+2,y+1,2,blink?1:3,ivory);
    if(index===1) rect(x-10,y-5,21,2,brass);
    if(index===2) {rect(x-12,y,3,7,c);rect(x+9,y,3,7,c);}
    if(index===3) {rect(x-7,y-8,13,3,c);rect(x-9,y-6,18,2,ink);}
    rect(x-6,y+9,13,8,c); rect(x-8,y+15,5,3,ink); rect(x+4,y+15,5,3,ink);
    rect(x-15,94,31,4,ink); rect(x-14,94,29,2,active?gold:sage);
    rect(x-12,98,25,12,"#395d49"); rect(x-8,100,16,8,ink);
    label(letters[index],x-1,102,active?gold:ivory);
  }
  function workshop() {
    // Two trunks carry the shared brief to agents and retained blocks to the press.
    rect(65,58,194,3,ink); rect(65,58,194,1,brass);
    for (const [i,x] of stations.entries()) {
      rect(x,58,2,8,brass);
      const ready=selected.includes(i);
      rect(x+13,88,2,18,ready?gold:green);
    }
    rect(77,104,262,5,ink); rect(77,104,262,1,sage);
    for(let x=77;x<334;x+=8) rect(x+Math.floor(time*8)%5,106,3,1,green);
    const speed=stage==="revise"?36:22;
    for(const i of selected) {
      const distance=332-stations[i];
      const x=stations[i]+(time*speed+i*26)%distance;
      rect(x,101,7,4,colors[i]); rect(x+2,102,3,1,ink);
    }
    // The intake desk and a small stack of stamped briefs.
    rect(19,93,64,5,ink); rect(20,92,62,3,brass); rect(24,98,4,14,ink); rect(74,98,4,14,ink);
    rect(20,85,22,6,ivory); rect(20,87,22,1,sage); rect(22,84,23,1,ivory);
    rect(46,73,28,17,ink); rect(49,70,22,14,green); sheet(53,57,15,17,brass);
    rect(47,83,28,5,sage); rect(50,85,18,1,ink);
    const pulse=Math.floor(time*16)%60;
    rect(65+pulse,55,5,4,ivory);
    tag("BRIEF",28,101);
    stations.forEach((x,i)=>agent(x,i,selected.includes(i)));
    // Flywheel, feed tray and reciprocating platen.
    const stroke=Math.round(Math.sin(time*3.6)*2);
    rect(327,92,90,9,ink); rect(329,91,86,6,green);
    rect(331,99,6,14,ink); rect(404,99,6,14,ink);
    rect(339,56,8,36,ink); rect(341,58,3,32,sage);
    rect(389,54,8,38,ink); rect(391,56,3,35,sage);
    rect(335,51,67,7,ink); rect(337,50,63,4,brass);
    rect(361,56,5,14+stroke,sage); rect(352,70+stroke,30,5,ink); rect(352,70+stroke,29,2,brass);
    rect(347,83,38,4,ink); rect(348,81,35,2,ivory);
    gear(394,75,12,time*1.5); gear(409,87,6,-time*2.6);
    sheet(358,32+stroke,19,19,brass);
    tag("WRITER",351,101);
    for(let i=0;i<3;i++) {rect(426+i,95-i*3,31,3,ivory);rect(427+i,97-i*3,30,1,sage);}
    rect(424,100,39,3,brass);rect(427,103,3,9,ink);rect(457,103,3,9,ink);
    tag("AGENTS",171,117);
  }
  function largePage(x,y,id,selectedDraft=false) {
    rect(x+4,y+4,74,73,"#254338");
    rect(x,y,74,73,ivory); rect(x+65,y,9,7,"#d5c9a5");
    rect(x+7,y+7,13,13,colors[id]); label(letters[id],x+11,y+9,ink,2);
    rect(x+25,y+9,31,3,ink); rect(x+25,y+15,23,1,sage);
    for(let i=0;i<6;i++) rect(x+8,y+27+i*5,53-(i%3===2?15:0),i%3===0?2:1,"#8e9876");
    if(selectedDraft) {
      rect(x+51,y+51,11,16,brass);rect(x+48,y+52,17,9,"#b66946");
      rect(x+50,y+50,13,13,"#b66946");rect(x+53,y+55,5,3,gold);
    }
  }
  function proofDesk() {
    rect(49,80,382,8,ink);rect(53,77,376,7,"#92734c");rect(52,78,376,2,brass);
    rect(63,87,10,25,ink);rect(404,87,10,25,ink);
    // Inkwell and a slanted editor's pencil.
    rect(63,67,13,10,ink);rect(65,65,9,3,sage);poly([[77,72],[89,50],[91,50],[81,73]],gold);
    gear(402,57,12,time); rect(399,69,5,9,brass);
    if(stage==="finish") {
      largePage(201,21+Math.round(Math.sin(time*1.7)),winner,true);
      tag("MANUSCRIPT",212,102);
      for(let i=0;i<17;i++) {
        const tick=(time*12+i*17)%85;
        const x=110+(i*39)%264+Math.round(Math.sin(time+i)*4);
        rect(x,14+tick,2,3,colors[i%4]);
      }
    } else {
      const slide=swap?Math.min(1,elapsed/.6):1;
      for(let i=0;i<2;i++) {
        const dest=i?276:130, start=i?130:276;
        largePage(Math.round(start+(dest-start)*slide),23-(i===0?Math.round(Math.sin(slide*Math.PI)*9):0),order[i]);
      }
      tag("REVIEWER",222,101);
    }
  }
  function paint() {
    wall();
    if(stage==="gather" || stage==="revise") workshop(); else proofDesk();
  }
  function tick(stamp) {
    const dt=last?Math.min(.08,(stamp-last)/1000):0;
    last=stamp; time+=dt; elapsed+=dt; paint();
    frame=requestAnimationFrame(tick);
  }
  function sync() {
    cancelAnimationFrame(frame); last=0;
    if(paused) elapsed=10;
    paint();
    if(!paused && !document.hidden) frame=requestAnimationFrame(tick);
  }
  canvas.addEventListener("pointerup",e=>{
    const box=canvas.getBoundingClientRect();
    const x=(e.clientX-box.left)*w/box.width, y=(e.clientY-box.top)*h/box.height;
    if(stage==="gather" || stage==="revise") {
      const i=stations.findIndex(pos=>Math.abs(pos-x)<=18);
      if(i>=0 && y>=60 && y<=112) onPick(i);
    } else if(stage==="review" && y>=20 && y<=97) {
      if(x>=130 && x<=204) onPick(0);
      if(x>=276 && x<=350) onPick(1);
    }
  });
  document.addEventListener("visibilitychange",sync);
  sync();
  return {
    update(next, picks, pair, winningId, flipped) {
      if(stage!==next || flipped!==swap) elapsed=paused?10:0;
      stage=next; selected=picks; order=pair; winner=winningId; swap=flipped; paint();
    },
    get paused() { return paused; },
    toggle() { paused=!paused; sync(); }
  };
}
