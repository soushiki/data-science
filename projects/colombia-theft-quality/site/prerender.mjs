// Build-time run of the template's render script (no packages).
// stdin: JSON {code, data}. stdout: JSON {id: html}.
import fs from 'fs';
import vm from 'vm';

const {code, data} = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = {};
const no = what => { throw new Error(`prerender: the render script may not use ${what}`); };
const esc = s => String(s).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const element = id => new Proxy({}, {
  get: (_, key) => no(`#${id}.${String(key)}`),
  set: (_, key, value) => {
    if (key === 'innerHTML') out[id] = String(value);
    else if (key === 'textContent') out[id] = esc(value);
    else no(`#${id}.${String(key)}`);
    return true;
  }
});
const document = new Proxy({getElementById: element}, {
  get: (target, key) => key in target ? target[key] : no(`document.${String(key)}`),
  set: (_, key) => no(`document.${String(key)}`)
});
vm.runInNewContext(code.replace('/*__DATA__*/null', () => JSON.stringify(data)), {document});
process.stdout.write(JSON.stringify(out));
