echo $1
echo "##### EXPR 1  #####"
python3 scripts/run_experiment.py --topic-a "royal kingdoms" --topic-b "secret societies" --theme $1
echo "##### EXPR 2  #####"
python3 scripts/run_experiment.py --topic-a "holidays" --topic-b "giant creatures" --theme $1
echo "##### EXPR 3  #####"
python3 scripts/run_experiment.py --topic-a "dinosaurs" --topic-b "underwater adventures" --theme $1
echo "##### EXPR 4  #####"
python3 scripts/run_experiment.py --topic-a "royal kingdoms" --topic-b "snowy adventures" --theme $1
echo "##### EXPR 5  #####"
python3 scripts/run_experiment.py --topic-a "sibling rivalry" --topic-b "space exploration" --theme $1
echo "##### EXPR 6  #####"
python3 scripts/run_experiment.py --topic-a "sports" --topic-b "time travel" --theme $1