document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('seq-form');
  const seqInput = document.getElementById('sequence');
  const exampleBtn = document.getElementById('example');
  const resultSec = document.getElementById('result');
  const summary = document.getElementById('summary');
  const raw = document.getElementById('raw');

  function showError(msg) {
    summary.innerHTML = `<div class="error">${msg}</div>`;
    raw.textContent = '';
    resultSec.classList.remove('hidden');
  }

  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const val = seqInput.value.trim();
    if (!val) return showError('Sequência vazia');

    const parts = val.split(',').map(s => s.trim()).filter(Boolean);
    if (parts.length !== 5) return showError('Forneça exatamente 5 IDs separados por vírgula');

    const seq = parts.map(x => Number(x));
    if (!seq.every(n => Number.isInteger(n) && n >= 0 && n <= 60)) {
      return showError('IDs devem ser inteiros entre 0 e 60');
    }

    summary.innerHTML = 'Enviando...';
    raw.textContent = '';
    resultSec.classList.remove('hidden');

    try {
      const res = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({sequence: seq})
      });

      const data = await res.json();
      if (!res.ok || !data.success) {
        return showError(data.error || 'Erro na predição');
      }

      const p = data.prediction;
      summary.innerHTML = `\n        <strong>Top-1:</strong> Gesto #${p.top1} - ${p.description}<br/>
        <strong>Confiança Top-1:</strong> ${(p.confidence_top1*100).toFixed(2)}%<br/>
        <strong>Top-3:</strong> ${p.top3.join(', ')}<br/>
        <strong>Top-6:</strong> ${p.top6.join(', ')}
      `;
      raw.textContent = JSON.stringify(data, null, 2);

    } catch (err) {
      showError('Erro ao contactar servidor: ' + err.message);
    }
  });

  exampleBtn.addEventListener('click', () => {
    seqInput.value = '56,6,1,38,60';
  });
});
