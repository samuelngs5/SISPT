#!/bin/bash

echo "🔧 Donner les droits d'exécution aux scripts jobs..."
chmod +x jobs/*.sh

echo "🔄 Conversion des scripts au format UNIX..."
dos2unix jobs/*.sh


echo "🧹 Suppression du contenu des dossiers logs et output..."
find output/ -type f -delete
find logs/ -type f -delete




echo " Activation de l'environnement virtuel..."
source ~/env_sispt/bin/activate

echo "✅ Setup terminé !"

sbatch jobs/job.sh
echo "🚀 Lancement des simulation "

