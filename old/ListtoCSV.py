inputFile = input("What is the input file? ")
with open(inputFile, "r") as input:
  with open("output.csv","w") as output:
    for line in input:
      outString = line[:-1] + ", "
      output.write(outString)