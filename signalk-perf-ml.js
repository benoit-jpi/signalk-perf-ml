const tf = require('@tensorflow/tfjs-node');

// 1. Vos données brutes (Exemple)
const donneesCompletes = [
    [10, 0.5, 22, 1, 105, 1], // Exemple où le résultat est 1
    [12, 0.7, 24, 0, 110, 0], // Exemple où le résultat est 0
    [8,  0.4, 19, 1, 95,  1],
    [15, 0.9, 30, 0, 130, 0],
    // ... Ajoutez le maximum de lignes réelles ici
];

const donneesACompleter = [
    [11, 0.6, 21, 1, 100], // Quelle sera la 6e colonne ?
    [9,  0.3, 20, 0, 98]   // Quelle sera la 6e colonne ?
];

// 2. Séparation Entrées (X) et Cibles (Y)
const xEntrainementRaw = donneesCompletes.map(ligne => ligne.slice(0, 5));
const yEntrainementRaw = donneesCompletes.map(ligne => [ligne[5]]); // Déjà des 0 ou 1

// 3. Conversion en Tensors
const tensorX = tf.tensor2d(xEntrainementRaw);
const tensorY = tf.tensor2d(yEntrainementRaw);
const tensorPredictionRaw = tf.tensor2d(donneesACompleter);

// 4. Normalisation des ENTRÉES (X) uniquement
const xMin = tensorX.min(0);
const xMax = tensorX.max(0);
const tensorXNorm = tensorX.sub(xMin).div(xMax.sub(xMin));
const tensorPredNorm = tensorPredictionRaw.sub(xMin).div(xMax.sub(xMin));

// 5. Architecture du Réseau de Neurones de Classification
const model = tf.sequential();
model.add(tf.layers.dense({ inputShape: [5], units: 16, activation: 'relu' }));
model.add(tf.layers.dense({ units: 8, activation: 'relu' }));

// CRUCIAL : 1 seul neurone de sortie avec 'sigmoid' pour obtenir une probabilité entre 0 et 1
model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));

// 6. Compilation avec la perte adaptée aux choix binaires
model.compile({
    optimizer: tf.train.adam(0.01),
    loss: 'binaryCrossentropy',
    metrics: ['accuracy'] // Permet de voir le % de bonnes réponses pendant l'entraînement
});

// 7. Entraînement et prédiction
async function executer() {
    console.log("Entraînement du classificateur en cours...");
    
    await model.fit(tensorXNorm, tensorY, {
        epochs: 150,
        shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                if (epoch % 50 === 0) {
                    console.log(`Époque ${epoch} : Perte = ${logs.loss.toFixed(4)} | Précision = ${(logs.accuracy * 100).toFixed(1)}%`);
                }
            }
        }
    });

    console.log("\nEntraînement terminé ! Prédiction des lignes incomplètes...");

    // Le modèle renvoie un chiffre entre 0 et 1 (ex: 0.12 ou 0.89)
    const predictionProbabilites = model.predict(tensorPredNorm);
    const valeursProbables = await predictionProbabilites.array();
    
    console.log("\n--- RÉSULTATS DES PRÉDICTIONS ---");
    donneesACompleter.forEach((ligne, index) => {
        const probabilite = valeursProbables[index][0];
        
        // On tranche : si c'est >= 0.5, on considère que c'est un 1, sinon un 0
        const classePredite = probabilite >= 0.5 ? 1 : 0;
        const certitude = (classePredite === 1 ? probabilite : (1 - probabilite)) * 100;

        console.log(`Entrées : [${ligne.join(', ')}]`);
        console.log(` -> Valeur estimée : ${classePredite} (Sûr à ${certitude.toFixed(1)}%)`);
        console.log(`    [Détail de la probabilité brute : ${probabilite.toFixed(4)}]\n`);
    });
}

executer();
