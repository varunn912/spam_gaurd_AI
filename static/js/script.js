document.addEventListener('DOMContentLoaded', function() {
    const detectForm = document.getElementById('detectForm');
    const messageInput = document.getElementById('message');
    const resultDisplay = document.getElementById('resultDisplay');
    const confidenceDisplay = document.getElementById('confidence');
    const loadingElement = document.getElementById('loading');
    const detectBtn = document.getElementById('detectBtn');

    // Check if all elements exist
    if (!detectForm || !messageInput || !resultDisplay || !confidenceDisplay || !loadingElement || !detectBtn) {
        console.error('Some required elements are missing from the DOM');
        return;
    }

    // Sample messages for quick testing
    const sampleMessages = [
        "Hey, are we still meeting for lunch tomorrow?",
        "Congratulations! You've won $1000! Click here to claim your prize now!",
        "Reminder: Your appointment is scheduled for 3 PM today.",
        "URGENT: Your account will be suspended. Verify now!",
        "Thanks for the birthday wishes! Hope you have a great day!",
        "FREE MONEY! Act now or lose this amazing opportunity!"
    ];

    // Add sample message buttons
    const sampleContainer = document.createElement('div');
    sampleContainer.className = 'sample-messages';
    sampleContainer.innerHTML = '<h3 style="margin: 20px 0 10px; color: #00ffff;">Try these sample messages:</h3>';
    
    sampleMessages.forEach((msg, index) => {
        const btn = document.createElement('button');
        btn.className = 'btn';
        btn.style.margin = '5px';
        btn.style.fontSize = '0.8rem';
        btn.style.padding = '8px 12px';
        btn.textContent = `Sample ${index + 1}`;
        btn.onclick = () => {
            messageInput.value = msg;
        };
        sampleContainer.appendChild(btn);
    });
    
    document.querySelector('.card:first-child').appendChild(sampleContainer);

    detectForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const message = messageInput.value.trim();
        
        if (!message) {
            alert('Please enter a message to analyze');
            return;
        }

        // Show loading state
        loadingElement.style.display = 'block';
        resultDisplay.textContent = '?';
        resultDisplay.className = 'result-display';
        confidenceDisplay.textContent = '';
        detectBtn.disabled = true;
        detectBtn.textContent = 'Analyzing...';

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ message: message })
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            
            if (data.error) {
                throw new Error(data.error);
            }

            // Display result
            if (data.prediction === 1) {
                resultDisplay.textContent = 'SPAM';
                resultDisplay.className = 'result-display spam';
            } else {
                resultDisplay.textContent = 'HAM';
                resultDisplay.className = 'result-display ham';
            }
            
            confidenceDisplay.textContent = `Confidence: ${(data.confidence * 100).toFixed(2)}%`;

        } catch (error) {
            console.error('Error:', error);
            resultDisplay.textContent = 'ERROR';
            resultDisplay.className = 'result-display spam';
            confidenceDisplay.textContent = 'Failed to analyze message: ' + error.message;
        } finally {
            // Hide loading state
            loadingElement.style.display = 'none';
            detectBtn.disabled = false;
            detectBtn.textContent = 'Detect Spam';
        }
    });

    // Real-time character counter
    const counter = document.createElement('div');
    counter.id = 'charCounter';
    counter.style.textAlign = 'right';
    counter.style.color = '#b0b0b0';
    counter.style.fontSize = '0.9rem';
    counter.style.marginTop = '5px';
    messageInput.parentNode.appendChild(counter);

    messageInput.addEventListener('input', function() {
        const count = this.value.length;
        counter.textContent = `${count} characters`;
    });

    // Initialize counter
    counter.textContent = '0 characters';
});