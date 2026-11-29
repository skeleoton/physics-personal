#include <iostream>
#include <vector>

int main() {
	int rows;
	int columns;
	int rowvalue;
	int columnvalue;

	std::cout<< "Specify rows: ";
	std::cin>> rows;
	std::cout<< "Rows: " << rows << '\n';


	std::cout<< "Specify columns: ";
	std::cin>> columns;
	std::cout<< "Columns: " << columns << '\n';
	
	int both = rows * columns;
	std::vector<std::vector<int>> element(rows, std::vector<int>(columns));
	
	std::cout<< "Your matrix has " << both << " elements!\n";
	
	for (int i=0; i< rows; i++) {
		for (int j=0; j < columns; j++) {
			std::cout<<"Value for row " << i << ", column "<< j <<": ";
			std::cin >> element[i][j];
		}
	}

	for (int i=0; i< rows; i++) {
		for (int j=0; j < columns; j++) {
			std::cout<<element[i][j]<<" ";
		}
		std::cout<<'\n';
	}

	return 0;
}
