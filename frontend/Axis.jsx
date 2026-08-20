import React, { useState, useRef, useEffect } from 'react';
import { Mic, Send, Volume2, VolumeX, Power, Settings, Activity } from 'lucide-react';

export default function VoiceAgentApp() {
  const [messages, setMessages] = useState([]);
  const [inputText, setInputText] = useState('');
  const [isListening, setIsListening] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [sessionStart] = useState(new Date());
  
  const recognitionRef = useRef(null);
  const synthesisRef = useRef(window.speechSynthesis);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      recognitionRef.current = new SpeechRecognition();
      recognitionRef.current.continuous = false;
      recognitionRef.current.interimResults = false;
      recognitionRef.current.lang = 'en-US';

      recognitionRef.current.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        setInputText(transcript);
        setIsListening(false);
      };

      recognitionRef.current.onerror = (event) => {
        console.error('Speech recognition error:', event.error);
        setIsListening(false);
      };

      recognitionRef.current.onend = () => {
        setIsListening(false);
      };
    }

    // Add initial message
    setMessages([{
      role: 'assistant',
      content: 'Initialization complete.\nI am ready to process your query. Input command?',
      timestamp: new Date()
    }]);

    return () => {
      if (recognitionRef.current) {
        recognitionRef.current.stop();
      }
      synthesisRef.current.cancel();
    };
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const formatTime = (date) => {
    return date.toTimeString().split(' ')[0];
  };

  const toggleListening = () => {
    if (!recognitionRef.current) {
      alert('Speech recognition is not supported in your browser.');
      return;
    }

    if (isListening) {
      recognitionRef.current.stop();
      setIsListening(false);
    } else {
      recognitionRef.current.start();
      setIsListening(true);
    }
  };

  const speak = (text) => {
    if (!voiceEnabled) return;

    synthesisRef.current.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    utterance.onstart = () => setIsSpeaking(true);
    utterance.onend = () => setIsSpeaking(false);
    utterance.onerror = () => setIsSpeaking(false);

    synthesisRef.current.speak(utterance);
  };

  const stopSpeaking = () => {
    synthesisRef.current.cancel();
    setIsSpeaking(false);
  };

  const processMessage = async (text) => {
    if (!text.trim()) return;

    const userMessage = { role: 'user', content: text, timestamp: new Date() };
    setMessages(prev => [...prev, userMessage]);
    setInputText('');
    setIsProcessing(true);

    try {
      const response = await fetch('https://api.anthropic.com/v1/messages', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: 'claude-sonnet-4-20250514',
          max_tokens: 1000,
          messages: [...messages, userMessage].map(msg => ({
            role: msg.role,
            content: msg.content
          }))
        })
      });

      const data = await response.json();
      const assistantText = data.content
        .filter(block => block.type === 'text')
        .map(block => block.text)
        .join('\n');

      const assistantMessage = { role: 'assistant', content: assistantText, timestamp: new Date() };
      setMessages(prev => [...prev, assistantMessage]);
      speak(assistantText);
    } catch (error) {
      console.error('Error:', error);
      const errorMessage = { 
        role: 'assistant', 
        content: '> ERROR: CONNECTION_FAILED\nUnable to process request. System malfunction detected.',
        timestamp: new Date()
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleSubmit = () => {
    processMessage(inputText);
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="flex flex-col h-screen bg-black text-green-500 font-mono">
      {/* Header */}
      <div className="border-b border-green-900 p-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 border-2 border-green-500 flex items-center justify-center">
              <Activity className="w-6 h-6" />
            </div>
            <h1 className="text-xl tracking-wider">AXIS</h1>
          </div>
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2 px-3 py-1 border border-green-500">
              <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse" />
              <span className="text-xs">SYSTEM_ONLINE</span>
            </div>
            <div className="text-xs text-green-700">PING: 24ms</div>
            <button
              onClick={() => {
                setVoiceEnabled(!voiceEnabled);
                if (isSpeaking) stopSpeaking();
              }}
              className="p-2 border border-green-500 hover:bg-green-500 hover:bg-opacity-10 transition-colors"
            >
              {voiceEnabled ? <Volume2 className="w-5 h-5" /> : <VolumeX className="w-5 h-5" />}
            </button>
            <button className="p-2 border border-green-500 hover:bg-green-500 hover:bg-opacity-10 transition-colors">
              <Settings className="w-5 h-5" />
            </button>
          </div>
        </div>
      </div>

      {/* Listening Status Bar */}
      {isListening && (
        <div className="border-b border-green-900 bg-green-950 bg-opacity-30 p-2 text-center">
          <div className="flex items-center justify-center gap-2">
            <div className="flex gap-1">
              <div className="w-1 h-4 bg-green-500 animate-pulse" style={{ animationDelay: '0ms' }} />
              <div className="w-1 h-4 bg-green-500 animate-pulse" style={{ animationDelay: '100ms' }} />
              <div className="w-1 h-4 bg-green-500 animate-pulse" style={{ animationDelay: '200ms' }} />
              <div className="w-1 h-4 bg-green-500 animate-pulse" style={{ animationDelay: '300ms' }} />
            </div>
            <span className="text-sm tracking-wide">[ LISTENING_MODE_ACTIVE ]</span>
          </div>
        </div>
      )}

      {/* Session Info */}
      <div className="p-4 text-center text-xs text-green-700 border-b border-green-900">
        SESSION_START: {formatTime(sessionStart)}
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-6 space-y-6">
        {messages.map((msg, idx) => (
          <div key={idx} className="space-y-2">
            {msg.role === 'assistant' ? (
              <div className="flex items-start gap-4">
                <div className="w-10 h-10 border-2 border-green-500 flex items-center justify-center flex-shrink-0 mt-1">
                  <Activity className="w-6 h-6" />
                </div>
                <div className="flex-1">
                  <div className="text-xs text-green-700 mb-2">
                    AXIS {formatTime(msg.timestamp)}
                  </div>
                  <div className="border border-green-500 p-4 bg-green-950 bg-opacity-20">
                    <pre className="whitespace-pre-wrap font-mono text-sm leading-relaxed">
                      {msg.content}
                    </pre>
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex justify-end">
                <div className="max-w-2xl">
                  <div className="text-xs text-green-700 mb-2 text-right">
                    REPLY: USER_NODE
                  </div>
                  <div className="flex items-start gap-4 justify-end">
                    <div className="border border-green-500 p-4 bg-green-950 bg-opacity-20 text-right">
                      <pre className="whitespace-pre-wrap font-mono text-sm leading-relaxed">
                        {msg.content}
                      </pre>
                    </div>
                    <div className="w-10 h-10 border-2 border-green-500 flex items-center justify-center flex-shrink-0">
                      <div className="w-5 h-5 bg-green-500" />
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        ))}
        
        {isProcessing && (
          <div className="flex items-start gap-4">
            <div className="w-10 h-10 border-2 border-green-500 flex items-center justify-center animate-pulse">
              <Activity className="w-6 h-6" />
            </div>
            <div className="flex-1">
              <div className="text-xs text-green-700 mb-2">
                AXIS {formatTime(new Date())}
              </div>
              <div className="border border-green-500 p-4 bg-green-950 bg-opacity-20">
                <div className="flex items-center gap-2">
                  <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse" />
                  <span className="text-sm">AWAITING_INPUT...</span>
                </div>
              </div>
            </div>
          </div>
        )}
        
        <div ref={messagesEndRef} />
      </div>

      {/* Input Area */}
      <div className="border-t-2 border-green-500 p-4">
        <div className="space-y-3">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 border border-green-500 flex items-center justify-center flex-shrink-0">
              <Send className="w-4 h-4" />
            </div>
            <input
              type="text"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="ENTER_COMMAND_OR_VOICE_INPUT..."
              disabled={isProcessing || isListening}
              className="flex-1 bg-transparent border border-green-500 px-4 py-3 focus:outline-none focus:border-green-400 disabled:opacity-50 placeholder-green-900 text-sm tracking-wide"
            />
            <button
              onClick={toggleListening}
              disabled={isProcessing}
              className={`w-12 h-12 border-2 flex items-center justify-center transition-all ${
                isListening
                  ? 'border-red-500 bg-red-950 bg-opacity-30 animate-pulse'
                  : 'border-green-500 hover:bg-green-500 hover:bg-opacity-10'
              } disabled:opacity-50`}
            >
              <Mic className={`w-6 h-6 ${isListening ? 'text-red-500' : ''}`} />
            </button>
            <button
              onClick={handleSubmit}
              disabled={!inputText.trim() || isProcessing || isListening}
              className="w-12 h-12 border-2 border-green-500 flex items-center justify-center hover:bg-green-500 hover:bg-opacity-10 transition-colors disabled:opacity-50"
            >
              <Activity className="w-6 h-6" />
            </button>
            <button className="w-12 h-12 border-2 border-green-500 flex items-center justify-center hover:bg-green-500 hover:bg-opacity-10 transition-colors">
              <Power className="w-6 h-6" />
            </button>
          </div>
          <div className="flex justify-between text-xs text-green-700">
            <span>[ SPACE ] TO TRANSMIT</span>
            <span>MODEL: V3.4 // CONNECTED</span>
          </div>
        </div>
      </div>
    </div>
  );
}