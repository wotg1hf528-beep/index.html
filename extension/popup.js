const toggle=document.getElementById("toggle"),state=document.getElementById("state");
const radios=[...document.querySelectorAll('input[name="mode"]')];
chrome.storage.local.get({protectionEnabled:true,protectionMode:"smart"},v=>{toggle.checked=v.protectionEnabled;state.textContent=toggle.checked?"الحماية المحلية مفعّلة":"الحماية متوقفة";radios.forEach(r=>r.checked=r.value===v.protectionMode)});
toggle.addEventListener("change",()=>{chrome.runtime.sendMessage({type:"SET_PROTECTION",enabled:toggle.checked});state.textContent=toggle.checked?"الحماية المحلية مفعّلة":"الحماية متوقفة"});
radios.forEach(r=>r.addEventListener("change",()=>chrome.runtime.sendMessage({type:"SET_MODE",mode:r.value})));
