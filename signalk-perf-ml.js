const tf = require('@tensorflow/tfjs-node');

const fs = require('fs');
const Papa = require('papaparse');

// 1. Lecture du fichier d'entrée (encodage utf-8)
const csvFile1 = fs.readFileSync('./input-data.csv', 'utf8');

// 2. Transformation en Array avec filtrage
const indexCibles1 = [3,4,5,6,7,11,14]; // Les index colonnes que vous voulez garder
const donneesComplete = [];

Papa.parse(csvFile1, {
    header: false,
    skipEmptyLines: true,
    dynamicTyping: true,
    step: function(row) {
        const ligneOriginale = row.data;

	// On filtre pour ne garder que les index choisis
        const ligneFiltree = indexCibles1.map(index => ligneOriginale[index]);
        
        // On ajoute ce tableau de ligne dans notre tableau
        donneesComplete.push(ligneFiltree);	
    },
    complete: function(results) {
        console.log("Tableau en entrée :", donneesComplete);
    }
});

// 3. Lecture du fichier à compléter (encodage utf-8)
const csvFile2 = fs.readFileSync('./uncomplete-data.csv', 'utf8');

// 4. Transformation en Array avec filtrage
const indexCibles2 = [3,4,5,6,7,11]; // Les index colonnes que vous voulez garder
const donneesACompleter = [];

Papa.parse(csvFile2, {
    header: false,
    skipEmptyLines: true,
    dynamicTyping: true,
    step: function(row) {
        const ligneOriginale = row.data;

	// On filtre pour ne garder que les index choisis
        const ligneFiltree = indexCibles2.map(index => ligneOriginale[index]);
        
        // On ajoute ce tableau de ligne dans notre tableau
        donneesACompleter.push(ligneFiltree);	
    },
    complete: function(results) {
        console.log("Tableau à compléter :", donneesACompleter);
    }
});

// 2. Séparation Entrées (X) et Cibles (Y)
const xEntrainementRaw = donneesComplete.map(ligne => ligne.slice(0, 6));
const yEntrainementRaw = donneesComplete.map(ligne => [ligne[6]]); // Déjà des 0 ou 1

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
model.add(tf.layers.dense({ inputShape: [6], units: 16, activation: 'relu' }));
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

        console.log(`[${ligne.join(', ')}, ${probabilite.toFixed(2)}]`);
//        console.log(` -> Valeur estimée : ${classePredite} (Sûr à ${certitude.toFixed(1)}%)`);
//        console.log(`    [Détail de la probabilité brute : ${probabilite.toFixed(4)}]\n`);
    });
}

executer();
