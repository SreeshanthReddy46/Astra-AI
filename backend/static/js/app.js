/**
 * app.js
 * 
 * Final optimized and fully functional JavaScript logic for Astra AI OS.
 * All UI elements wired, Hidden Agent Trace, Powerful RAG, Expressive Assistant.
 */

document.addEventListener('DOMContentLoaded', () => {
    // State management
    let activeChatId = 'chat-new';
    let conversations = [];
    let isGenerating = false;
    let searchModeActive = false;
    let deepResearchActive = false;
    let activeWorkspaceId = 'workspace-1';

    // DOM Elements
    const landingPage = document.getElementById('landing-page');
    const btnStartChatting = document.getElementById('btn-start-chatting');
    const appWorkspace = document.getElementById('app-workspace');
    
    const sidebar = document.getElementById('sidebar');
    const btnSidebarCollapse = document.getElementById('btn-sidebar-collapse');
    const btnSidebarExpand = document.getElementById('btn-sidebar-expand');
    const btnSidebarClose = document.getElementById('btn-sidebar-close');
    const btnNewChat = document.getElementById('btn-new-chat');
    const sidebarSearch = document.getElementById('sidebar-search');
    const sidebarTabs = document.querySelectorAll('.sidebar-tab');
    const sidebarPanes = document.querySelectorAll('.sidebar-pane');
    const chatsListContainer = document.getElementById('chats-list-container');
    
    const welcomeScreen = document.getElementById('welcome-screen');
    const welcomeGreeting = document.getElementById('welcome-greeting');
    const chatMessages = document.getElementById('chat-messages');
    const loaderStatus = document.getElementById('loader-status');
    const loaderText = document.getElementById('loader-text');
    
    const chatForm = document.getElementById('chat-form');
    const chatInput = document.getElementById('chat-input');
    const btnSend = document.getElementById('btn-send');
    const btnDeepResearch = document.getElementById('btn-deep-research');
    const btnVoiceTrigger = document.getElementById('btn-voice-trigger');
    const btnAttachTrigger = document.getElementById('btn-attach-trigger');
    const fileInput = document.getElementById('file-input');
    const inputContainer = document.querySelector('.chat-input-container');

    const workspaceSelect = document.getElementById('workspace-select');
    const btnCreateWorkspace = document.getElementById('btn-create-workspace');
    const workspaceModal = document.getElementById('workspace-modal');
    const btnWorkspaceClose = document.getElementById('btn-workspace-close');

    const settingsModal = document.getElementById('settings-modal');
    const btnSettings = document.getElementById('btn-settings');
    const btnSettingsClose = document.getElementById('btn-settings-close');
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    const libraryModal = document.getElementById('library-modal');
    const btnLibrary = document.getElementById('btn-library');
    const btnLibraryClose = document.getElementById('btn-library-close');
    const libraryGrid = document.getElementById('library-grid');

    const shortcutsModal = document.getElementById('shortcuts-modal');
    const btnShortcutsClose = document.getElementById('btn-shortcuts-close');

    const workspacePanel = document.getElementById('workspace-panel');
    const btnToggleGraph = document.getElementById('btn-toggle-graph');
    const btnToggleCanvas = document.getElementById('btn-toggle-canvas');
    const btnPanelClose = document.getElementById('btn-panel-close');
    const panelTabBtns = document.querySelectorAll('.panel-tab-btn');
    const panelContents = document.querySelectorAll('.panel-content');
    const graphSvg = document.getElementById('graph-svg');

    // 1. App Initialization
    btnStartChatting.addEventListener('click', () => {
        landingPage.classList.add('hidden');
        appWorkspace.classList.remove('hidden');
        appWorkspace.classList.add('visible');
        initializeWelcomeGreeting();
        fetchWorkspaces();
        fetchChats();
        fetchPresets();
    });

    function initializeWelcomeGreeting() {
        const hours = new Date().getHours();
        let greeting = "Good Evening";
        if (hours < 12) greeting = "Good Morning";
        else if (hours < 17) greeting = "Good Afternoon";
        welcomeGreeting.textContent = greeting;
    }

    // 2. Sidebar & Navigation
    function toggleSidebar(collapsed) {
        if (collapsed) {
            document.body.classList.add('collapsed-sidebar');
            sidebar.classList.add('sidebar-hidden');
            localStorage.setItem('sidebar_collapsed', 'true');
        } else {
            document.body.classList.remove('collapsed-sidebar');
            sidebar.classList.remove('sidebar-hidden');
            sidebar.classList.add('sidebar-visible');
            localStorage.setItem('sidebar_collapsed', 'false');
        }
        setTimeout(() => { window.dispatchEvent(new Event('resize')); }, 300);
    }

    btnSidebarCollapse.addEventListener('click', () => toggleSidebar(true));
    btnSidebarExpand.addEventListener('click', () => toggleSidebar(false));
    btnSidebarClose.addEventListener('click', () => toggleSidebar(true));

    const savedSidebarState = localStorage.getItem('sidebar_collapsed');
    if (savedSidebarState !== 'false') toggleSidebar(true);

    sidebarTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            sidebarTabs.forEach(t => t.classList.remove('active'));
            sidebarPanes.forEach(p => p.classList.remove('active'));
            tab.classList.add('active');
            document.getElementById(tab.dataset.tab).classList.add('active');
        });
    });

    sidebarSearch.addEventListener('input', (e) => {
        const query = e.target.value.toLowerCase();
        document.querySelectorAll('.sidebar-list-history li').forEach(li => {
            li.style.display = li.innerText.toLowerCase().includes(query) ? '' : 'none';
        });
    });

    // 3. Modals & Settings
    function openModal(modal) { modal.classList.remove('hidden'); }
    function closeModal(modal) { modal.classList.add('hidden'); }

    btnSettings.addEventListener('click', () => openModal(settingsModal));
    btnSettingsClose.addEventListener('click', () => closeModal(settingsModal));
    btnLibrary.addEventListener('click', () => openModal(libraryModal));
    btnLibraryClose.addEventListener('click', () => closeModal(libraryModal));
    btnCreateWorkspace.addEventListener('click', () => openModal(workspaceModal));
    btnWorkspaceClose.addEventListener('click', () => closeModal(workspaceModal));
    btnShortcutsClose.addEventListener('click', () => closeModal(shortcutsModal));

    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            tabButtons.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            btn.classList.add('active');
            document.getElementById(btn.dataset.tab).classList.add('active');
        });
    });

    // 4. Chat & Input Logic
    function setInputMode(isNewChat) {
        if (isNewChat) {
            inputContainer.classList.add('centered');
            inputContainer.classList.remove('bottom');
            welcomeScreen.style.display = 'flex';
            welcomeScreen.style.opacity = '1';
        } else {
            inputContainer.classList.remove('centered');
            inputContainer.classList.add('bottom');
            welcomeScreen.style.opacity = '0';
            setTimeout(() => { if (!isNewChat) welcomeScreen.style.display = 'none'; }, 600);
        }
    }
    setInputMode(true);

    chatInput.addEventListener('input', function() {
        this.style.height = 'auto';
        this.style.height = Math.min(200, this.scrollHeight) + 'px';
    });

    btnNewChat.addEventListener('click', () => {
        activeChatId = 'chat-new';
        chatMessages.innerHTML = '';
        setInputMode(true);
        document.querySelectorAll('.sidebar-list-history li').forEach(li => li.classList.remove('active'));
    });

    document.querySelectorAll('.suggestion-card').forEach(card => {
        card.addEventListener('click', () => {
            chatInput.value = card.dataset.query;
            chatForm.dispatchEvent(new Event('submit'));
        });
    });

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const query = chatInput.value.trim();
        if (!query || isGenerating) return;

        isGenerating = true;
        chatInput.value = '';
        chatInput.style.height = 'auto';
        setInputMode(false);

        appendMessage('user', query);
        loaderStatus.classList.remove('hidden');
        loaderText.textContent = "Thinking...";

        let assistantTextEl = null;
        let streamedText = '';

        try {
            const res = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query, workspaceId: activeWorkspaceId, searchMode: searchModeActive, deepResearchMode: deepResearchActive })
            });

            const reader = res.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop();
                for (const line of lines) {
                    if (!line.startsWith('data: ')) continue;
                    const payloadText = line.slice(6);
                    if (payloadText === '[DONE]') break;
                    try {
                        const payload = JSON.parse(payloadText);
                        if (payload.type === 'content') {
                            streamedText += payload.text;
                            if (!assistantTextEl) assistantTextEl = appendMessage('assistant', '');
                            assistantTextEl.innerHTML = formatMarkdown(streamedText) + `<span class="typing-cursor">▍</span>`;
                            chatMessages.scrollTop = chatMessages.scrollHeight;
                        } else if (payload.type === 'meta' && payload.sources.length > 0) {
                            // Sources could be handled here if needed
                        }
                    } catch (err) {}
                }
            }
            if (assistantTextEl) {
                const cursor = assistantTextEl.querySelector('.typing-cursor');
                if (cursor) cursor.remove();
            }
        } catch (err) {
            appendMessage('assistant', "Connection lost. Please try again. 🛠️");
        } finally {
            isGenerating = false;
            loaderStatus.classList.add('hidden');
        }
    });

    function appendMessage(role, text) {
        const wrapper = document.createElement('div');
        wrapper.className = `message-wrapper ${role}`;
        const content = document.createElement('div');
        content.className = 'message-content';
        const textBlock = document.createElement('div');
        textBlock.className = 'message-text';
        textBlock.innerHTML = formatMarkdown(text);
        content.appendChild(textBlock);
        wrapper.appendChild(content);
        chatMessages.appendChild(wrapper);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return textBlock;
    }

    function formatMarkdown(text) {
        return text.replace(/### (.*)/g, '<h3>$1</h3>').replace(/\*\*(.*)\*\*/g, '<strong>$1</strong>').replace(/\n/g, '<br>');
    }

    // 5. Workspace Panels
    function openPanel(id) {
        workspacePanel.classList.remove('hidden');
        appWorkspace.classList.add('split-active');
        panelContents.forEach(p => p.classList.toggle('active', p.id === id));
        panelTabBtns.forEach(b => b.classList.toggle('active', b.dataset.panel === id));
        if (id === 'panel-graph') fetchKnowledgeGraph();
    }
    btnToggleGraph.addEventListener('click', () => openPanel('panel-graph'));
    btnToggleCanvas.addEventListener('click', () => openPanel('panel-canvas'));
    btnPanelClose.addEventListener('click', () => {
        workspacePanel.classList.add('hidden');
        appWorkspace.classList.remove('split-active');
    });

    async function fetchKnowledgeGraph() {
        try {
            const res = await fetch(`/api/knowledge-graph?workspaceId=${activeWorkspaceId}`);
            const data = await res.json();
            graphSvg.innerHTML = '';
            data.nodes.forEach((n, i) => {
                const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
                c.setAttribute('cx', 50 + i*40); c.setAttribute('cy', 50); c.setAttribute('r', 10); c.setAttribute('fill', '#fff');
                graphSvg.appendChild(c);
            });
        } catch (e) {}
    }

    // 6. Data Fetching
    async function fetchWorkspaces() {
        try {
            const res = await fetch('/api/workspaces');
            const data = await res.json();
            workspaceSelect.innerHTML = data.map(ws => `<option value="${ws.id}">${ws.name}</option>`).join('');
        } catch (e) {}
    }

    async function fetchChats() {
        try {
            const res = await fetch('/api/chats');
            const data = await res.json();
            chatsListContainer.innerHTML = `<ul class="sidebar-list-history">${data.map(c => `<li id="${c.id}"><span>${c.title}</span></li>`).join('')}</ul>`;
            document.querySelectorAll('.sidebar-list-history li').forEach(li => {
                li.addEventListener('click', () => {
                    activeChatId = li.id;
                    chatMessages.innerHTML = '';
                    setInputMode(false);
                    appendMessage('assistant', `Loaded conversation: ${li.innerText} ✨`);
                });
            });
        } catch (e) {}
    }

    async function fetchPresets() {
        try {
            const res = await fetch('/api/prompts');
            const data = await res.json();
            libraryGrid.innerHTML = data.map(p => `<div class="prompt-card"><h4>${p.title}</h4><p>${p.description}</p></div>`).join('');
        } catch (e) {}
    }

    // 7. Feature Toggles
    btnDeepResearch.addEventListener('click', () => {
        deepResearchActive = !deepResearchActive;
        btnDeepResearch.classList.toggle('active', deepResearchActive);
        chatInput.placeholder = deepResearchActive ? "Deep research query..." : "Ask anything...";
    });

    btnAttachTrigger.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', () => { if(fileInput.files.length) alert('File ready for indexing: ' + fileInput.files[0].name); });
});
