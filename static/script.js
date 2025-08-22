document.getElementById('predict-btn').addEventListener('click',async () => {
    const textInput = document.getElementById('text-input').value;
    const resultContainer = document.getElementById('result-container');
    const predictedEmotionSpan = document.getElementById('predicted-emotion');
    const loadingSpinner = document.getElementById('loading-spinner');

    if (textInput.trim() === ''){
        console.log('Error , Please Enter some text')
        return;
    }

    loadingSpinner.classList.remove('hidden')
    resultContainer.classList.add('hidden')

    try {
        const response = await fetch('http://127.0.0.1:5000/predict' , {
            method : 'POST',
            headers : {
                'Content-Type' : 'application/json',
            },
            body : JSON.stringify({text : textInput}),
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || 'Prediction Failed' );
        }

        const data = await response.json()

        predictedEmotionSpan.textContent = data.emotion;
        resultContainer.classList.remove('hidden');
    } catch(error) {
        console.error('Error :', error)
        predictedEmotionSpan.textContent = 'Error in prediction emotion.';
        resultContainer.classList.remove('hidden')
    } finally {
        loadingSpinner.classList.add('hidden')
    }

});