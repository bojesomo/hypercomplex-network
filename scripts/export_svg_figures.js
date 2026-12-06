// Export the inline SVG figures of an HTML source as standalone vector PDFs for the paper.
// Figures carrying data-name="<name>" are written to <outDir>/<name>.pdf; for the original
// docs/pdf_src/hyperavnet.html (no data-name) the fixed list below is used, in order.
// usage: NODE_PATH=$(npm root -g) node scripts/export_svg_figures.js docs/pdf_src/hyperavnet.html paper/figures
//        NODE_PATH=$(npm root -g) node scripts/export_svg_figures.js docs/pdf_src/hiav_figures.html paper/figures
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const [src, outDir] = process.argv.slice(2);
  const legacy = ['arch_overview', 'hamilton', 'hyper_ir', 'hcf_block', 'fusion_schedule', 'distillation'];
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://' + path.resolve(src));
  const figs = await p.$$eval('figure svg', els => els.map(e => [e.closest('figure').dataset.name || null, e.outerHTML]));
  for (let i = 0; i < figs.length; i++) {
    const name = figs[i][0] || legacy[i];
    if (!name) continue;
    const q = await b.newPage();
    await q.setContent(`<html><head><style>html,body{margin:0;background:#fff}svg{display:block;width:1000px;height:auto}
      svg text{font-family:Inter,'Liberation Sans',sans-serif}</style></head><body>${figs[i][1]}</body></html>`);
    const box = await q.$eval('svg', e => { const r = e.getBoundingClientRect(); return [Math.ceil(r.width), Math.ceil(r.height)]; });
    await q.pdf({ path: path.join(outDir, name + '.pdf'), width: box[0] + 'px', height: (box[1] + 2) + 'px',
                  printBackground: true, pageRanges: '1' });
    await q.close();
    console.log(name, box);
  }
  await b.close();
})();
