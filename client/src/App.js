import React, { useState, useEffect } from 'react';
import { Radar, Bar } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  RadialLinearScale,
  PointElement,
  LineElement,
  Filler,
  Tooltip,
  Legend,
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
} from 'chart.js';
import './App.css';

ChartJS.register(
  RadialLinearScale, PointElement, LineElement, Filler, Tooltip, Legend,
  CategoryScale, LinearScale, BarElement, Title
);

// --- Configuration Data ---
const parameterInfo = {
    ph: { name: 'pH', example: 7.4, range: [0, 14] },
    Hardness: { name: 'Hardness', example: 120, range: [0, 400] },
    Solids: { name: 'Solids', example: 800, range: [0, 40000] },
    Chloramines: { name: 'Chloramines', example: 3.5, range: [0, 10] },
    Sulfate: { name: 'Sulfate', example: 200, range: [0, 500] },
    Conductivity: { name: 'Conductivity', example: 350, range: [0, 1000] },
    Organic_carbon: { name: 'Organic Carbon', example: 8, range: [0, 30] },
    Trihalomethanes: { name: 'Trihalomethanes', example: 60, range: [0, 150] },
    Turbidity: { name: 'Turbidity', example: 3, range: [0, 7] },
    Dissolved_Oxygen: { name: 'Dissolved Oxygen', example: 8, range: [0, 14] },
    Temperature: { name: 'Temperature', example: 15, range: [0, 30] },
    Nitrate: { name: 'Nitrate', example: 5, range: [0, 50] },
    Salinity: { name: 'Salinity', example: 0.2, range: [0, 2] }
};
const features = Object.keys(parameterInfo);

// --- Chart Components ---
const RadarChart = ({ inputs }) => {
    const data = {
        labels: features.map(f => parameterInfo[f].name),
        datasets: [{
            label: 'Parameter Levels',
            data: features.map(f => {
                const val = parseFloat(inputs[f]) || 0;
                const [min, max] = parameterInfo[f].range;
                return ((val - min) / (max - min)) * 100; // Normalize
            }),
            backgroundColor: 'rgba(59, 130, 246, 0.2)',
            borderColor: 'rgba(59, 130, 246, 1)',
            borderWidth: 2,
        }],
    };
    const options = {
        scales: { r: { angleLines: { color: '#e5e7eb' }, grid: { color: '#e5e7eb' }, suggestedMin: 0, suggestedMax: 100 } },
        plugins: { legend: { display: false } },
    };
    return <Radar data={data} options={options} />;
};

const ImportanceChart = ({ importanceData }) => {
    if (!importanceData || !Array.isArray(importanceData) || importanceData.length === 0) {
        return <p>Feature importance data is loading or not available.</p>;
    }

    const data = {
        labels: importanceData.map(d => d.feature),
        datasets: [{
            label: 'Feature Importance',
            data: importanceData.map(d => d.importance),
            backgroundColor: 'rgba(34, 197, 94, 0.5)',
            borderColor: 'rgba(34, 197, 94, 1)',
            borderWidth: 1,
        }],
    };
    const options = {
        indexAxis: 'y',
        responsive: true,
        plugins: {
            legend: { display: false },
            title: { display: true, text: 'Factors Influencing Prediction' },
        },
    };
    return <Bar options={options} data={data} />;
};

// --- Main App Component ---
export default function App() {
    const [inputs, setInputs] = useState(features.reduce((acc, key) => ({ ...acc, [key]: '' }), {}));
    const [result, setResult] = useState(null);
    const [isLoading, setIsLoading] = useState(false);
    const [modelPerformance, setModelPerformance] = useState([]);
    const [isFormValid, setIsFormValid] = useState(false);

    useEffect(() => {
        const fetchPerformanceData = async () => {
            try {
                const response = await fetch('http://127.0.0.1:5000/model_performance');
                const data = await response.json();
                setModelPerformance(data);
            } catch (error) {
                console.error("Could not fetch model performance data:", error);
            }
        };
        fetchPerformanceData();
    }, []);
    
    // Effect to validate the form whenever inputs change
    useEffect(() => {
        const allFieldsFilled = features.every(key => inputs[key] !== '' && !isNaN(parseFloat(inputs[key])));
        setIsFormValid(allFieldsFilled);
    }, [inputs]);

    const handleInputChange = (e) => {
        const { name, value } = e.target;
        setInputs(prev => ({ ...prev, [name]: value }));
    };

    const handleSubmit = async () => {
        if (!isFormValid) {
            alert("Please fill all input fields with valid numbers.");
            return;
        }
        setIsLoading(true);
        setResult(null);

        try {
            const backendUrl = 'http://127.0.0.1:5000/predict';
            const response = await fetch(backendUrl, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(inputs)
            });
            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.error || 'Network response was not ok');
            }
            const data = await response.json();
            setResult(data);
        } catch (error) {
            console.error("Error fetching prediction:", error);
            alert(`Error connecting to backend: ${error.message}. Please ensure the Flask server is running.`);
        } finally {
            setIsLoading(false);
        }
    };

    const getStatusClass = (status) => {
        if (!status) return '';
        return `status-${status.toLowerCase()}`;
    };

    return (
        <div className="container">
            <header className="header">
                <h1>Water Quality Analysis</h1>
                <p>Enter water sample values for a high-level prediction and data visualization.</p>
            </header>

            <div className="card">
                <h2>1. Input Water Sample Data</h2>
                <div className="form-grid">
                    {features.map(key => (
                        <div key={key}>
                            <label htmlFor={key}>{parameterInfo[key].name}</label>
                            <input
                                type="number"
                                id={key}
                                name={key}
                                value={inputs[key]}
                                onChange={handleInputChange}
                                className="input-field"
                                placeholder={`e.g. ${parameterInfo[key].example}`}
                            />
                        </div>
                    ))}
                </div>
                <button onClick={handleSubmit} disabled={isLoading || !isFormValid} className="submit-button">
                    {isLoading ? 'Analyzing...' : 'Analyze Water Quality'}
                </button>
            </div>

            {result && (
                <div className="card">
                    <h2>2. Analysis Results</h2>
                    {result.status === 'Error' ? (
                        <div className="status-box status-unsafe">
                            <p>Analysis Error</p>
                            <span className="status-text" style={{fontSize: '1rem', marginTop: '1rem'}}>
                                {result.recommendations ? result.recommendations[0] : "An unknown error occurred on the backend."}
                            </span>
                        </div>
                    ) : (
                        <>
                            <div className="results-header">
                                <div className={`status-box ${getStatusClass(result.status)}`}>
                                    <p>Overall Status</p>
                                    <span className="status-text">{result.status}</span>
                                </div>
                                <div className={`status-box ${getStatusClass(result.status)}`}>
                                    <p>Purity Score</p>
                                    <span className="status-text">{Math.round(result.purity)}%</span>
                                </div>
                            </div>

                            <div className="results-grid">
                                <div>
                                    <h2>Parameter Balance</h2>
                                    <RadarChart inputs={inputs} />
                                </div>
                                <div>
                                    <h2>Model Insights</h2>
                                    <ImportanceChart importanceData={result.featureImportance} />
                                </div>
                            </div>

                            {result.recommendations && result.recommendations.length > 0 && (
                                <div style={{marginTop: '2rem'}}>
                                    <h2>Recommendations</h2>
                                    <ul className="recommendations-list">
                                        {result.recommendations.map((rec, index) => (
                                            <li key={index}>{rec}</li>
                                        ))}
                                    </ul>
                                </div>
                            )}
                        </>
                    )}
                </div>
            )}
            
            <div className="card">
                <h2>Comparative Model Performance</h2>
                <div className="overflow-x-auto">
                    <table className="performance-table">
                        <thead>
                            <tr>
                                <th>Model</th>
                                <th className="text-center">Accuracy</th>
                                <th className="text-center">F1-Score</th>
                                <th className="text-center">Precision</th>
                                <th className="text-center">Recall</th>
                            </tr>
                        </thead>
                        <tbody>
                            {modelPerformance.map((perf, index) => (
                                <tr key={perf.Model} className={index === 0 ? 'highlight-row' : ''}>
                                    <td>{perf.Model}</td>
                                    <td className="text-center">{(perf.Accuracy * 100).toFixed(2)}%</td>
                                    <td className="text-center">{(perf['F1-Score'] * 100).toFixed(2)}%</td>
                                    <td className="text-center">{(perf.Precision * 100).toFixed(2)}%</td>
                                    <td className="text-center">{(perf.Recall * 100).toFixed(2)}%</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    );
}
