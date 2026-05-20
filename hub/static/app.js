/* app.js — MediAI Hub Interactive Logic */

/* ─── Generic form helper ─────────────────────────────────────── */
async function submitForm(formId, endpoint, onSuccess) {
  const form = document.getElementById(formId);
  const btn  = form.querySelector('[type=submit]');
  const spinner = form.querySelector('.spinner');

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    btn.disabled = true;
    if (spinner) spinner.style.display = 'block';

    try {
      const res  = await fetch(endpoint, { method: 'POST', body: new FormData(form) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Prediction failed');
      onSuccess(data);
    } catch (err) {
      alert('Error: ' + err.message);
    } finally {
      btn.disabled = false;
      if (spinner) spinner.style.display = 'none';
    }
  });
}

/* ─── Binary Result Renderer ──────────────────────────────────── */
function showBinaryResult(data) {
  const box  = document.getElementById('result-box');
  const icon = document.getElementById('result-icon');
  const text = document.getElementById('result-text');
  const sub  = document.getElementById('result-sub');

  box.style.display = 'block';
  box.className = 'result-box ' + (data.is_positive ? 'positive' : 'negative');
  icon.textContent = data.is_positive ? '⚠️' : '✅';
  text.textContent = data.result;
  sub.textContent  = data.is_positive
    ? 'Please consult a healthcare professional for further evaluation.'
    : 'No signs detected based on the provided data.';

  box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/* ─── Diabetes Page ───────────────────────────────────────────── */
if (document.getElementById('diabetes-form')) {
  submitForm('diabetes-form', '/diabetes/predict', showBinaryResult);
}

/* ─── Heart Page ──────────────────────────────────────────────── */
if (document.getElementById('heart-form')) {
  submitForm('heart-form', '/heart/predict', showBinaryResult);
}

/* ─── Pneumonia Page ──────────────────────────────────────────── */
const uploadZone = document.getElementById('upload-zone');
if (uploadZone) {
  const fileInput   = document.getElementById('xray-file');
  const preview     = document.getElementById('preview-img');
  const submitBtn   = document.getElementById('pneumonia-submit');
  const spinner     = document.getElementById('pneumonia-spinner');
  const resultBox   = document.getElementById('result-box');
  const resultIcon  = document.getElementById('result-icon');
  const resultText  = document.getElementById('result-text');
  const resultSub   = document.getElementById('result-sub');
  const confFill    = document.getElementById('conf-fill');
  const confLabel   = document.getElementById('conf-label');

  // Drag & drop styling
  uploadZone.addEventListener('dragover',  (e) => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
  uploadZone.addEventListener('dragleave', ()  => uploadZone.classList.remove('drag-over'));
  uploadZone.addEventListener('drop', (e) => {
    e.preventDefault(); uploadZone.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) { fileInput.files = e.dataTransfer.files; handleFile(); }
  });

  fileInput.addEventListener('change', handleFile);

  function handleFile() {
    const file = fileInput.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      preview.src = e.target.result;
      preview.style.display = 'block';
    };
    reader.readAsDataURL(file);
    submitBtn.disabled = false;
  }

  document.getElementById('pneumonia-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const file = fileInput.files[0];
    if (!file) return;
    submitBtn.disabled = true;
    spinner.style.display = 'block';

    const fd = new FormData();
    fd.append('file', file);

    try {
      const res  = await fetch('/pneumonia/predict', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail);

      resultBox.style.display = 'block';
      resultBox.className = 'result-box ' + (data.is_positive ? 'positive' : 'negative');
      resultIcon.textContent = data.is_positive ? '🫁' : '✅';
      resultText.textContent = data.result;
      resultSub.textContent  = `Confidence: ${data.confidence}%`;
      confFill.style.width   = data.confidence + '%';
      confLabel.textContent  = data.confidence + '%';
      resultBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (err) {
      alert('Error: ' + err.message);
    } finally {
      submitBtn.disabled = false;
      spinner.style.display = 'none';
    }
  });
}

/* ─── Calorie Page ────────────────────────────────────────────── */
if (document.getElementById('calorie-form')) {
  const form       = document.getElementById('calorie-form');
  const btn        = form.querySelector('[type=submit]');
  const spinner    = form.querySelector('.spinner');
  const resultDiv  = document.getElementById('calorie-result');
  const calNum     = document.getElementById('calorie-num');

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    btn.disabled = true;
    if (spinner) spinner.style.display = 'block';

    try {
      const res  = await fetch('/calorie/predict', { method: 'POST', body: new FormData(form) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail);

      resultDiv.style.display = 'block';
      // Animate count-up
      const target = data.calories;
      let current = 0;
      const step = target / 40;
      const interval = setInterval(() => {
        current = Math.min(current + step, target);
        calNum.textContent = current.toFixed(1);
        if (current >= target) clearInterval(interval);
      }, 25);
      resultDiv.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (err) {
      alert('Error: ' + err.message);
    } finally {
      btn.disabled = false;
      if (spinner) spinner.style.display = 'none';
    }
  });
}

/* ─── Chatbot Page ────────────────────────────────────────────── */
const chatMessages = document.getElementById('chat-messages');
if (chatMessages) {
  const chatInput = document.getElementById('chat-input');
  const sendBtn   = document.getElementById('send-btn');

  async function sendMessage() {
    const msg = chatInput.value.trim();
    if (!msg) return;

    appendMessage('user', msg);
    chatInput.value = '';
    sendBtn.disabled = true;

    const typingEl = appendTyping();

    const fd = new FormData();
    fd.append('msg', msg);

    try {
      const res  = await fetch('/chatbot/get', { method: 'POST', body: fd });
      const data = await res.json();
      typingEl.remove();
      appendMessage('bot', data.answer);
    } catch (err) {
      typingEl.remove();
      appendMessage('bot', '⚠️ Something went wrong. Please try again.');
    } finally {
      sendBtn.disabled = false;
    }
  }

  function appendMessage(role, text) {
    const div = document.createElement('div');
    div.className = `message ${role}`;
    div.innerHTML = `
      <div class="message-avatar">${role === 'bot' ? '🏥' : '👤'}</div>
      <div class="message-bubble">${text.replace(/\n/g, '<br>')}</div>`;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return div;
  }

  function appendTyping() {
    const div = document.createElement('div');
    div.className = 'message bot';
    div.innerHTML = `
      <div class="message-avatar">🏥</div>
      <div class="message-bubble">
        <div class="typing-indicator">
          <span></span><span></span><span></span>
        </div>
      </div>`;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return div;
  }

  sendBtn.addEventListener('click', sendMessage);
  chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });
}

/* ─── Navbar scroll effect ────────────────────────────────────── */
window.addEventListener('scroll', () => {
  const nav = document.querySelector('.navbar');
  if (nav) nav.style.borderBottomColor = window.scrollY > 20
    ? 'rgba(255,255,255,0.1)' : 'rgba(255,255,255,0.07)';
});
